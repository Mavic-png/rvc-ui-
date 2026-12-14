# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.file_io import read_text, write_text_atomic
from tools import updater


class TestUpdaterAndIo(unittest.TestCase):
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
        for bat_name in ("run.bat", "go-rvc-studio-qt-safe.bat", "build_exe.bat"):
            with open(os.path.join(ROOT, bat_name), "rb") as bf:
                raw = bf.read()
            self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n"), "%s 必须保持纯 CRLF 换行" % bat_name)
            self.assertNotIn(b"if errorlevel 1", raw.lower(), "%s 不能用仅匹配正数的 if errorlevel 1" % bat_name)


if __name__ == "__main__":
    unittest.main()
