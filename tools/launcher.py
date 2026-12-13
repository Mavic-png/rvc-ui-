# -*- coding: utf-8 -*-
"""RVC Studio 跨编码防呆启动器（纯标准库，彻底规避 Windows cmd.exe UTF-8/LF 乱码与截断）。"""
import importlib.util
import os
import subprocess
import sys

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"


def _msgbox(title, text):
    if os.environ.get("RVC_NO_CRASH_POPUP") == "1":
        return
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, str(text), str(title), 0x10)
        except Exception:
            pass


def _find_rvc_root(app_dir):
    cands = []
    env_dir = (os.environ.get("RVC_DIR") or "").strip()
    if env_dir:
        cands.append(env_dir)
    cands.extend((app_dir, os.path.dirname(app_dir)))
    for cand in cands:
        if os.path.isdir(os.path.join(cand, "configs")) and os.path.isdir(os.path.join(cand, "assets")):
            return cand
    return None


def _probe_pyside6_subprocess(py):
    """在子进程中验证 PySide6 可定位，规避当前进程 sys.path_importer_cache 缓存与 --user 路径不可见问题。"""
    try:
        rc = subprocess.call(
            [py, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PySide6') else 1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return rc == 0
    except Exception:
        return False


def _ensure_pyside6():
    if importlib.util.find_spec("PySide6") is not None:
        return True
    py = sys.executable
    if _probe_pyside6_subprocess(py):
        return True
    print("[RVC Studio] 检测到当前 RVC 运行环境尚未安装 PySide6，正在自动安装...")
    print("[RVC Studio] 目标解释器: %s" % py)
    pkg = "PySide6>=6.6,<7"
    cmds = [
        [py, "-m", "pip", "install", "--no-input", pkg, "-i", TSINGHUA_PYPI],
        [py, "-m", "pip", "install", "--no-input", pkg],
    ]
    for idx, cmd in enumerate(cmds):
        if idx == 1:
            print("[RVC Studio] 镜像源失败，正在尝试官方 PyPI 源...")
        try:
            rc = subprocess.call(cmd, timeout=300)
        except subprocess.TimeoutExpired:
            print("[RVC Studio] 安装超时，尝试下一源...")
            rc = 1
        if rc == 0 and _probe_pyside6_subprocess(py):
            print("[RVC Studio] PySide6 安装成功！")
            return True
    err = (
        "PySide6 自动安装失败，请检查网络后在 RVC 根目录命令行（CMD/PowerShell，不要进 python >>>）执行：\n\n"
        "\"%s\" -m pip install PySide6" % py
    )
    print("\n[RVC Studio] " + err)
    _msgbox("RVC Studio 依赖安装失败", err)
    return False


def main():
    raw_args = list(sys.argv[1:])
    safe_mode = "--safe" in raw_args
    dry_check = "--check-only" in raw_args
    extra_args = [a for a in raw_args if a not in ("--safe", "--check-only")]
    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    entry = os.path.join(app_dir, "rvc_studio_qt.py")
    if not os.path.isfile(entry):
        msg = "未找到核心文件 rvc_studio_qt.py，请重新解压完整发布包。"
        print("[RVC Studio] " + msg)
        _msgbox("RVC Studio 启动失败", msg)
        return 1

    rvc_root = _find_rvc_root(app_dir)
    if rvc_root is None:
        msg = (
            "未在当前目录、上一级目录或 RVC_DIR 中找到原版 RVC 的 configs / assets 目录。\n\n"
            "当前目录：%s\n\n"
            "请将 RVC Studio 全部文件直接平铺覆盖进原版 RVC 根目录（与 runtime、assets、configs 同级）。" % app_dir
        )
        print("[RVC Studio] " + msg)
        _msgbox("RVC Studio 目录位置错误", msg)
        return 1

    if not _ensure_pyside6():
        return 1

    if dry_check:
        print("LAUNCHER_CHECK_OK")
        return 0

    env = os.environ.copy()
    if not (env.get("RVC_DIR") or "").strip():
        env["RVC_DIR"] = rvc_root
    if safe_mode:
        env["RVC_CUDA_GRAPH"] = "0"
        print("[RVC Studio 安全模式] 正在启动（已关闭 CUDA Graph，保留终端报错输出）...")
        rc = subprocess.call([sys.executable, "-X", "utf8", entry] + extra_args, cwd=app_dir, env=env)
        if rc != 0:
            print("\n[RVC Studio 安全模式] 异常退出（代码 %d），详细日志见 rvc_studio_qt_error.log" % rc)
        return rc

    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    pyw = os.path.join(py_dir, "pythonw.exe")
    if os.path.isfile(pyw):
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            subprocess.Popen(
                [pyw, "-X", "utf8", entry] + extra_args,
                cwd=app_dir, env=env, creationflags=flags, close_fds=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return 0
        except OSError as exc:
            msg = "无法拉起图形界面进程（%s）：%s" % (pyw, exc)
            print("[RVC Studio] " + msg)
            _msgbox("RVC Studio 启动失败", msg)
            return 1
    return subprocess.call([sys.executable, "-X", "utf8", entry] + extra_args, cwd=app_dir, env=env)


if __name__ == "__main__":
    sys.exit(main())
