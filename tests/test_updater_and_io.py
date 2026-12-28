# -*- coding: utf-8 -*-
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.studio_runtime.file_io import read_text, write_text_atomic
from tools import updater
from tools.voice_presets import VOICE_PRESET_KEYS, preset_name, read_named_presets


class TestVoicePresets(unittest.TestCase):
    def test_names_trimmed_distinct_and_rename_safe(self):
        names = {"日常": {}, "Song": {}}
        self.assertEqual(preset_name("  轻声  ", names), "轻声")
        self.assertEqual(preset_name("song", names, "Song"), "song")
        for invalid in (None, "", " \t ", "A\nB", "日常", " SONG ", "长" * 65):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                preset_name(invalid, names)

    def test_only_voice_controls_cross_models(self):
        self.assertIn("tools/voice_presets.py", updater.MANAGED_FILES)
        values = dict(pitch=13, formant=-85, naturalness=75, index_rate=21, rms_mix_rate=26,
                      protect=33, deess=30, eq_high=2, voice_sim=5, clarity=False)
        self.assertEqual(set(values) - {"clarity"}, set(VOICE_PRESET_KEYS))
        private = dict(index="other.index", pth="other.pth", host="ASIO", asio_input_channel=3,
                       block_time=20, input_gain=125, output_gain=80, fx_rack={})
        source = dict(values, **private)
        bounds = {k: (-600, 600) for k in source}
        read = read_named_presets({" 对话 ": source}, bounds)
        source["pitch"] = 0
        self.assertEqual(read, {"对话": values})

    def test_partial_and_malformed_voice_presets(self):
        limits = {"pitch": (-24, 24), "formant": (-600, 600), "protect": (0, 50)}
        for empty in (None, [], 1, {"a": []}, {"": {"pitch": 4}}):
            self.assertEqual(read_named_presets(empty, limits), {})
        raw = {"A": {"pitch": 8, "formant": 601, "clarity": "false"},
               "a": {"pitch": 12}, "B": {"pitch": True, "protect": 51},
               "C": {"formant": -600, "clarity": False}}
        self.assertEqual(read_named_presets(raw, limits),
                         {"A": {"pitch": 8}, "C": {"formant": -600, "clarity": False}})


class TestBackupRetention(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = Path(tmp.name)
        self.root = self.app / "backups"
        for rel in (*updater.REQUIRED_CORE_FILES, "tools/updater.py"):
            path = self.app / rel
            path.parent.mkdir(exist_ok=True)
            path.write_text("x = 1\n", encoding="utf-8")
        with mock.patch.object(updater.shutil, "rmtree") as remove:
            directory, self.meta = updater.create_backup(self.app)
            remove.assert_not_called()
        self.backup = Path(directory)

    def _prune(self, keep=0, protect_name=None):
        # 只核对清理候选，实际不删除。退出测试后由 TemporaryDirectory 回收临时文件。
        with mock.patch.object(updater.shutil, "rmtree") as remove:
            updater._prune_backups(self.root, keep=keep, protect_name=protect_name)
        return remove

    def _copy(self, suffix, **changes):
        dest = self.root / (self.backup.name + "_" + str(suffix))
        shutil.copytree(self.backup, dest)
        meta = dict(self.meta, name=dest.name)
        meta.update(changes)
        (dest / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return dest

    def test_prune_counts_only_auto_backups_and_keeps_protected_with_numeric_suffix(self):
        older = self._copy(9)
        self._copy(10)
        personal = self._copy("personal")
        (personal / "notes.txt").write_text("keep", encoding="utf-8")
        remove = self._prune(keep=2, protect_name=self.backup.name)
        remove.assert_called_once_with(str(older), ignore_errors=True)

    def test_legacy_is_restorable_but_never_pruned(self):
        legacy = dict(self.meta)
        legacy.pop("format")
        (self.backup / "meta.json").write_text(json.dumps(legacy), encoding="utf-8")
        self._prune().assert_not_called()
        self.assertEqual(updater.list_backups(self.app)[0]["name"], self.backup.name)
        restored = updater.restore_backup(self.app, self.backup.name)
        self.assertEqual(restored["applied"], self.meta["files"])

    def test_prune_rejects_malformed_unmanaged_and_modified_directories(self):
        self._copy("manual")
        self._copy(1, format="other")
        self._copy(2, name="wrong")
        self._copy(3, created_at="2000-01-01 00:00:00")
        self._copy(4, files=["../rvc_engine.py"])
        self._copy(5, files=[None])
        (self._copy(6) / "meta.json").write_text("{", encoding="utf-8")
        (self._copy(7) / "tools" / "notes.txt").write_text("keep", encoding="utf-8")
        (self._copy(8) / "empty").mkdir()
        self._copy(9, files=self.meta["files"] + ["tools/launcher.py"])
        self._prune(protect_name=self.backup.name).assert_not_called()

    def test_prune_skips_links_and_windows_junctions_without_following_them(self):
        real_lstat = os.lstat
        for path in (self.root, self.backup, self.backup / "meta.json",
                     self.backup / "tools", self.backup / "tools" / "updater.py"):
            for symlink in (True, False):
                def fake_lstat(entry):
                    info = real_lstat(entry)
                    if Path(entry) != path:
                        return info
                    if symlink:
                        return SimpleNamespace(st_mode=stat.S_IFLNK)
                    return SimpleNamespace(st_mode=info.st_mode,
                                           st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)

                with self.subTest(path=path, symlink=symlink), mock.patch.object(os, "lstat", fake_lstat):
                    self._prune().assert_not_called()


class TestUpdaterAndIo(unittest.TestCase):
    def test_asio_prefs_do_not_enable_on_malformed_settings(self):
        from tools.audio_backend import _read_preferences
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "settings.json")
            path.write_text('{"enable_asio":"false"}', encoding="utf-8")
            self.assertEqual(_read_preferences(path), (False, False))
            path.write_text("{", encoding="utf-8")
            self.assertEqual(_read_preferences(path), (False, False))
            Path(str(path) + ".bak").write_text(
                '{"enable_asio":true,"host":"ASIO"}', encoding="utf-8"
            )
            self.assertEqual(_read_preferences(path), (True, True))
            self.assertIn("tools/audio_backend.py", updater.MANAGED_FILES)

    def test_asio_import_order_fallback_and_safe_mode(self):
        from tools import audio_backend as backend
        key = "SD_ENABLE_ASIO"
        attempts = []
        driver = object()

        def load(name):
            self.assertEqual(name, "sounddevice")
            attempts.append(os.environ.get(key))
            if key in os.environ:
                raise OSError("missing ASIO DLL")
            return driver

        with mock.patch.dict(os.environ), mock.patch.object(backend.importlib, "import_module", load):
            os.environ.pop(key, None)
            self.assertEqual(backend._load_sounddevice(False, False), (driver, ""))
            self.assertEqual(backend._load_sounddevice(True, False), (driver, "missing ASIO DLL"))
            self.assertNotIn(key, os.environ)
            os.environ[key] = "0"
            self.assertEqual(backend._load_sounddevice(True, True), (driver, ""))
            self.assertEqual(os.environ[key], "0")
            self.assertEqual(attempts, [None, "1", None, None])

    def test_file_io_encodings_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            p_utf = os.path.join(td, "u.txt")
            write_text_atomic(p_utf, "你好 RVC\r\n第二行")
            self.assertEqual(read_text(p_utf), "你好 RVC\n第二行")
            p_gb = os.path.join(td, "g.txt")
            with open(p_gb, "wb") as f:
                f.write("中文GB18030".encode("gb18030"))
            self.assertEqual(read_text(p_gb), "中文GB18030")

    def test_updater_path_and_url_security(self):
        self.assertIsNone(updater._is_safe_relpath("../evil.py"))
        self.assertIsNone(updater._is_safe_relpath("rvc_studio_qt_settings.json."))
        self.assertIsNone(updater._is_safe_relpath("rvc_studio_qt_settings.json "))
        self.assertIsNone(updater._is_safe_relpath("assets/weights/a.pth"))
        with self.assertRaises(ValueError):
            updater._build_url("https://github.com/a/b", "http://evil-mirror.example.com")
        self.assertTrue(
            updater._build_url("https://github.com/a/b", "ghproxy.net").startswith("https://ghproxy.net/")
        )
        # 远端白名单禁止注入 .exe/.dll
        src = 'MANAGED_FILES = frozenset({"tools/ok_mod.py", "malware.exe", "bad.dll"})'
        ef, _ = updater._parse_managed_from_source(src)
        self.assertIn("tools/ok_mod.py", ef)
        self.assertNotIn("malware.exe", ef)
        self.assertNotIn("bad.dll", ef)

    def test_updater_extract_backup_and_no_pycache_pollution(self):
        with tempfile.TemporaryDirectory() as td:
            install_dir = os.path.join(td, "app")
            os.makedirs(os.path.join(install_dir, "tools"), exist_ok=True)
            for rel in ("rvc_studio_qt.py", "rvc_engine.py", "tools/updater.py"):
                with open(os.path.join(install_dir, *rel.split("/")), "w", encoding="utf-8") as f:
                    f.write("x = 1\n")
            # 同秒连续两次备份不互相覆盖，且 restore_backup 不在 backups/ 下污染 __pycache__
            bdir1, m1 = updater.create_backup(install_dir, current_version="v3.1.12", target_version="v3.1.13")
            bdir2, m2 = updater.create_backup(install_dir, current_version="v3.1.12", target_version="v3.1.13")
            self.assertNotEqual(bdir1, bdir2)
            self.assertTrue(os.path.isfile(os.path.join(bdir1, "meta.json")))
            updater.restore_backup(install_dir, m1["name"])
            self.assertFalse(os.path.exists(os.path.join(bdir1, "__pycache__")))
            self.assertFalse(os.path.exists(os.path.join(bdir1, "tools", "__pycache__")))

            # 验证 _extract_and_validate_zip 校验通过且拒绝语法错误
            zpath = os.path.join(td, "ok.zip")
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("repo-v1/rvc_studio_qt.py", "a = 1\n")
                zf.writestr("repo-v1/rvc_engine.py", "b = 2\n")
                zf.writestr("repo-v1/rvc_studio_qt_settings.json", "{}")
            stage = os.path.join(td, "stage")
            os.makedirs(stage, exist_ok=True)
            rels, _, _ = updater._extract_and_validate_zip(zpath, stage)
            self.assertEqual(rels, ["rvc_engine.py", "rvc_studio_qt.py"])
            self.assertFalse(os.path.exists(os.path.join(stage, "rvc_studio_qt_settings.json")))

            # 验证 ZIP 符号链接条目会被跳过而非写入源码
            zlink = os.path.join(td, "symlink.zip")
            with zipfile.ZipFile(zlink, "w") as zf:
                zf.writestr("rvc_studio_qt.py", "a = 1\n")
                zf.writestr("rvc_engine.py", "b = 2\n")
                zi = zipfile.ZipInfo("tools/launcher.py")
                zi.external_attr = (0o120777 << 16)
                zf.writestr(zi, "../../../evil")
            stage2 = os.path.join(td, "stage2")
            os.makedirs(stage2, exist_ok=True)
            rels2, _, _ = updater._extract_and_validate_zip(zlink, stage2)
            self.assertNotIn("tools/launcher.py", rels2)
            self.assertFalse(os.path.exists(os.path.join(stage2, "tools", "launcher.py")))

    def test_launcher_exit_code_and_bat_crlf(self):
        from tools import launcher

        self.assertEqual(launcher._format_exit_code(0), "0")
        self.assertEqual(launcher._format_exit_code(-1073740791), "-1073740791 (0xC0000409)")
        self.assertEqual(launcher._format_exit_code(-1073741819), "-1073741819 (0xC0000005)")
        for bat_name in ("run.bat", "go-rvc-studio-qt-safe.bat"):
            with open(os.path.join(ROOT, bat_name), "rb") as bf:
                raw = bf.read()
            self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n"), "%s 必须保持纯 CRLF 换行" % bat_name)
            self.assertNotIn(b"if errorlevel 1", raw.lower(), "%s 不能用仅匹配正数的 if errorlevel 1" % bat_name)


if __name__ == "__main__":
    unittest.main()
