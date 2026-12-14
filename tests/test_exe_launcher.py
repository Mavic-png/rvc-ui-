# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import exe_launcher


class TestExeLauncher(unittest.TestCase):
    def _write(self, path, content=""):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def test_get_app_dir_frozen_and_source(self):
        with tempfile.TemporaryDirectory() as td:
            exe_path = os.path.join(td, "RVC Studio.exe")
            self.assertEqual(
                exe_launcher.get_app_dir(frozen=True, executable=exe_path),
                os.path.abspath(td),
            )
            src_path = os.path.join(td, "tools", "exe_launcher.py")
            self.assertEqual(
                exe_launcher.get_app_dir(frozen=False, file_path=src_path),
                os.path.abspath(td),
            )

    def test_find_rvc_root_priority_and_layout(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "base")
            child = os.path.join(base, "client")
            other = os.path.join(td, "other")
            os.makedirs(child)
            os.makedirs(other)
            self.assertIsNone(exe_launcher.find_rvc_root(child, env_dir=""))
            os.makedirs(os.path.join(base, "configs"))
            os.makedirs(os.path.join(base, "assets"))
            # 上一级目录含 configs+assets 时兼容“客户端放在子目录”的布局
            self.assertEqual(exe_launcher.find_rvc_root(child, env_dir=""), os.path.abspath(base))
            # 本目录自身即 RVC 根
            self.assertEqual(exe_launcher.find_rvc_root(base, env_dir=""), os.path.abspath(base))
            # RVC_DIR 优先
            os.makedirs(os.path.join(other, "configs"))
            os.makedirs(os.path.join(other, "assets"))
            self.assertEqual(exe_launcher.find_rvc_root(base, env_dir=other), os.path.abspath(other))

    def test_find_python_priority_and_windowsapps_filter(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "base")
            app = os.path.join(base, "app")
            env_dir = os.path.join(td, "envbase")
            os.makedirs(app)
            app_py = os.path.join(base, "runtime", "python.exe")
            self._write(app_py)
            # 上一级（RVC 根）runtime 优先于系统 Python
            self.assertEqual(
                exe_launcher.find_python(app, base, env_dir="", which=lambda n: None),
                os.path.abspath(app_py),
            )
            # RVC_DIR 的 runtime 优先级最高
            env_py = os.path.join(env_dir, "runtime", "python.exe")
            self._write(env_py)
            self.assertEqual(
                exe_launcher.find_python(app, base, env_dir=env_dir, which=lambda n: None),
                os.path.abspath(env_py),
            )
            # 回退系统 Python，跳过 WindowsApps 存根
            sys_py = os.path.join(td, "sys", "python.exe")
            self._write(sys_py)
            stub = os.path.join(td, "WindowsApps", "python.exe")
            self._write(stub)
            self.assertEqual(
                exe_launcher.find_python(app, None, env_dir="", which=lambda n: stub),
                None,
            )
            self.assertEqual(
                exe_launcher.find_python(app, None, env_dir="", which=lambda n: sys_py),
                os.path.abspath(sys_py),
            )

    def test_build_launch_plan_launcher_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            tools_dir = os.path.join(td, "tools")
            os.makedirs(tools_dir)
            py = os.path.join(td, "runtime", "python.exe")
            pyw = os.path.join(td, "runtime", "pythonw.exe")
            self._write(py)
            self._write(pyw)
            self._write(os.path.join(td, "rvc_studio_qt.py"))
            launcher_path = os.path.join(tools_dir, "launcher.py")
            self._write(launcher_path)

            cmd, flags = exe_launcher.build_launch_plan(py, td, [])
            self.assertEqual(cmd[:4], [py, "-X", "utf8", launcher_path])
            self.assertEqual(flags, exe_launcher.CREATE_NO_WINDOW)

            cmd, flags = exe_launcher.build_launch_plan(py, td, ["--safe", "--check-only"])
            self.assertIn("--safe", cmd)
            self.assertEqual(flags, exe_launcher.CREATE_NEW_CONSOLE)

            # 老版本缺少 tools/launcher.py 时回退直接启动 rvc_studio_qt.py
            cmd, flags = exe_launcher.build_launch_plan(
                py, td, [], has_launcher=False, isfile=os.path.isfile
            )
            self.assertEqual(cmd[0], pyw)
            self.assertIn(os.path.join(td, "rvc_studio_qt.py"), cmd)
            self.assertEqual(flags, exe_launcher.CREATE_NO_WINDOW)

            cmd, flags = exe_launcher.build_launch_plan(
                py, td, ["--safe"], has_launcher=False, isfile=os.path.isfile
            )
            self.assertEqual(cmd[0], py)
            self.assertNotIn("--safe", cmd)
            self.assertEqual(flags, exe_launcher.CREATE_NEW_CONSOLE)

    def test_build_bat_is_ascii_crlf_and_safe_errorlevel(self):
        with open(os.path.join(ROOT, "build_exe.bat"), "rb") as bf:
            raw = bf.read()
        raw.decode("ascii")
        self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n"), "build_exe.bat 必须保持纯 CRLF 换行")
        self.assertNotIn(b"if errorlevel 1", raw.lower(), "build_exe.bat 不能用仅匹配正数的 if errorlevel 1")


if __name__ == "__main__":
    unittest.main()
