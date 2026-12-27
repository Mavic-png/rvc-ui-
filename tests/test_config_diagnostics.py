"""Session diagnostics are deterministic and need neither Qt nor an audio driver."""
import copy
import unittest

from tools.config_diagnostics import ConfigDiagnostics
from tools.updater import MANAGED_FILES


class TestConfigDiagnostics(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.diag = ConfigDiagnostics(lambda: self.now)
        self.st = dict(running=True, sr=48000, block_ms=60, output_cushion_ms=50,
                       underflows=0, output_underruns=0, index_requested=False, index_backend="none",
                       stats_epoch=1, blocks_seen=0, recent_block_ms=[])
        self.assertEqual(self.poll(), [])

    def poll(self, *, blocks=0, ms=60., app=0, device=0, loading=False, **changes):
        self.st["recent_block_ms"] = (self.st["recent_block_ms"] + [ms] * blocks)[-600:]
        self.st["blocks_seen"] += blocks
        self.st["underflows"] += app + device
        self.st["output_underruns"] += app
        self.st.update(changes)
        before = copy.deepcopy(self.st)
        hints = self.diag.poll(self.st, loading=loading)
        self.assertEqual(self.st, before)
        return hints

    def test_slow_blocks_without_growth_never_prompt_for_buffer(self):
        self.assertEqual(self.poll(blocks=300, ms=90), [])
        self.now += 75
        self.assertEqual(self.poll(blocks=300, ms=110), [])

    def test_app_only_uses_recent_p99_in_the_same_window(self):
        self.poll(blocks=100, ms=20)
        msg, = self.poll(blocks=5, ms=65, app=2)
        for part in ("应用欠载", "新增 2 次", "65.0 ms", "50 ms", "游戏模式", "小幅上调", "复测"):
            self.assertIn(part, msg)
        self.assertEqual(self.poll(blocks=8, app=1), [])
        self.now += 31
        self.assertEqual(self.poll(blocks=600, ms=20), [])
        msg, = self.poll(app=1)
        self.assertIn("20.0 ms", msg)
        self.assertNotIn("上调", msg)

    def test_equal_p99_does_not_request_more_buffer(self):
        msg, = self.poll(blocks=100, ms=50, app=1)
        self.assertNotIn("上调", msg)

    def test_device_takes_precedence_and_does_not_suggest_changing_inference(self):
        msg, = self.poll(blocks=160, app=3, device=2)
        self.assertIn("设备欠载", msg)
        self.assertIn("虚拟声卡", msg)
        self.assertNotIn("上调", msg)
        self.assertEqual(self.poll(app=1, blocks=50), [])
        self.now += 31
        msg, = self.poll(app=1, blocks=601)
        self.assertIn("上调", msg)

    def test_warmup_reset_and_cushion_changes_exclude_old_costs(self):
        msg, = self.poll(app=1, blocks=4)
        self.assertIn("样本不足", msg)
        self.poll(blocks=200, ms=120)
        self.now += 31
        msg, = self.poll(app=1, output_cushion_ms=35)
        self.assertIn("样本不足", msg)
        self.now += 31
        msg, = self.poll(app=1, blocks=120, ms=18)
        self.assertNotIn("上调", msg)
        self.assertEqual(self.poll(stats_epoch=2, blocks_seen=0, recent_block_ms=[],
                                   underflows=0, output_underruns=0), [])
        self.assertEqual(self.poll(blocks=130), [])

    def test_old_counter_and_stop_are_not_new_incidents(self):
        self.st.update(output_underruns=5, underflows=8, blocks_seen=230)
        self.diag = ConfigDiagnostics(lambda: self.now)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(running=False), [])
        self.assertEqual(self.poll(running=True, app=2), [])

    def test_model_change_excludes_previous_blocks(self):
        self.poll(route_epoch=1, blocks=100)
        self.poll(blocks=200)
        msg, = self.poll(route_epoch=2, app=1)
        self.assertIn("样本不足", msg)

    def test_device_incident_does_not_follow_the_previous_route(self):
        self.poll(route_epoch=1, blocks=120, device=1)
        self.poll(route_epoch=2)
        msg, = self.poll(blocks=150, app=1)
        self.assertIn("小幅上调", msg)

    def test_index_loading_disabled_and_recovery(self):
        self.assertEqual(self.poll(index_requested=True, loading=True), [])
        self.now += 15
        self.assertEqual(self.poll(loading=True), [])
        self.assertEqual(self.poll(), [])
        self.now += 1
        self.assertEqual(self.poll(index_backend="cpu_faiss"), [])
        self.now += 10
        self.assertEqual(self.poll(index_requested=False, index_backend="none"), [])
        self.assertEqual(self.poll(index_requested=True), [])
        self.now += 3
        msg, = self.poll()
        self.assertIn("检索后端未启用", msg)
        self.now += 120
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(index_backend="gpu_fp16"), [])
        self.assertEqual(self.poll(index_backend="none", index_mismatch=(768, 256)), [])
        self.now += 3
        msg, = self.poll()
        self.assertIn("768", msg)
        self.assertIn("256", msg)

    def test_failure_events_are_scoped_and_do_not_repeat_private_paths(self):
        for error, category in [
            ("Invalid sample rate (-9997)", "采样率"),
            ("ASIO 驱动拒绝当前采样率", "采样率"),
            ("CUDA error: device lost", "显卡"),
            ("TDR reset", "显卡"),
            ("索引维度不匹配", "索引"),
        ]:
            with self.subTest(error=error):
                diag = ConfigDiagnostics()
                msg, = diag.failure(error + " private-file.index")
                self.assertIn(category, msg)
                self.assertNotIn("private-file", msg)
                self.assertEqual(diag.failure(error), [])
        self.assertEqual(self.diag.failure("设备不可用 -9996"), [])
        self.assertEqual(self.diag.failure("模型文件不存在"), [])
        self.assertIn("CUDA Graph", self.diag.failure("unknown", cuda=True)[0])
        self.assertIn("索引切换失败", self.diag.failure("unknown", index=True)[0])
        self.assertIn("保持当前音频接口", self.diag.failure("错误码 -9997")[0])

    def test_module_is_shipped_by_updater(self):
        self.assertIn("tools/config_diagnostics.py", MANAGED_FILES)

    def test_older_status_without_timing_window_still_works(self):
        self.assertEqual(self.diag.poll({"running": True}), [])
