# -*- coding: utf-8 -*-
"""RVC Studio 跨编码防呆启动器（纯标准库，彻底规避 Windows cmd.exe UTF-8/LF 乱码与截断）。"""
import importlib.util
import os
import subprocess
import sys
import time

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"


def _format_exit_code(rc):
    if rc < 0 or rc >= 0x80000000:
        return "%d (0x%08X)" % (rc, rc & 0xFFFFFFFF)
    return str(rc)


def _read_recent_error_tail(app_dir, since_ts, max_lines=16):
    log_path = os.path.join(app_dir, "rvc_studio_qt_error.log")
    try:
        if not os.path.isfile(log_path) or os.path.getmtime(log_path) + 2.0 < since_ts:
            return ""
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        return "\n".join(lines[-max_lines:]).strip()
    except Exception:
        return ""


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


def _check_pyside6_import(py):
    """子进程验证 PySide6.QtCore 可真正导入，区分缺失与 DLL 损坏/拦截。"""
    code = (
        "import importlib.util, sys\n"
        "if importlib.util.find_spec('PySide6') is None:\n"
        "    sys.exit(2)\n"
        "try:\n"
        "    import PySide6.QtCore\n"
        "except ModuleNotFoundError as e:\n"
        "    sys.stderr.write(str(e))\n"
        "    sys.exit(2)\n"
        "except Exception as e:\n"
        "    sys.stderr.write('%s: %s' % (type(e).__name__, e))\n"
        "    sys.exit(3)\n"
    )
    try:
        proc = subprocess.run(
            [py, "-X", "utf8", "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if proc.returncode == 0:
            return "ok", ""
        if proc.returncode == 2:
            return "missing", (proc.stderr or "").strip()
        detail = (proc.stderr or "").strip() or ("退出码 %s" % _format_exit_code(proc.returncode))
        return "broken", detail
    except Exception as exc:
        return "missing", str(exc)


def _probe_pyside6_subprocess(py):
    """在子进程中验证 PySide6 可正常导入。"""
    status, _ = _check_pyside6_import(py)
    return status == "ok"


def _ensure_pyside6():
    py = sys.executable
    status, detail = _check_pyside6_import(py)
    if status == "ok":
        return True
    if status == "broken":
        err = (
            "检测到 PySide6 已安装但无法加载 Qt 核心组件：\n%s\n\n"
            "常见原因：杀毒软件拦截了 PySide6 DLL、缺少 VC++ 运行库，或 PySide6 残损。\n"
            "建议：\n"
            "1. 将 RVC 目录加入 Windows Defender / 杀毒软件白名单；\n"
            "2. 在 RVC 根目录命令行执行重装：\n"
            "\"%s\" -m pip install --force-reinstall \"PySide6>=6.6,<7\""
            % (detail, py)
        )
        print("\n[RVC Studio] " + err)
        _msgbox("RVC Studio 依赖加载失败", err)
        return False
    print("[RVC Studio] 检测到当前 RVC 运行环境尚未安装 PySide6，正在自动安装...")
    print("[RVC Studio] 目标解释器: %s" % py)
    pkg = "PySide6>=6.6,<7"
    cmds = [
        ("清华镜像 (HTTPS)", [py, "-m", "pip", "install", "--no-input", pkg, "-i", TSINGHUA_PYPI]),
        ("清华镜像 (兼容旧证书)", [py, "-m", "pip", "install", "--no-input", pkg, "-i", TSINGHUA_PYPI, "--trusted-host", "pypi.tuna.tsinghua.edu.cn"]),
        ("官方 PyPI 源", [py, "-m", "pip", "install", "--no-input", pkg]),
    ]
    for idx, (label, cmd) in enumerate(cmds):
        if idx > 0:
            print("[RVC Studio] 上一源失败，正在尝试 %s..." % label)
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
    t0 = time.time()
    if safe_mode:
        env["RVC_CUDA_GRAPH"] = "0"
        env["RVC_DISABLE_ASIO"] = "1"
        print("[RVC Studio 安全模式] 正在启动（已关闭 CUDA Graph 和 ASIO 路由，保留终端报错输出）...")
        rc = subprocess.call([sys.executable, "-X", "utf8", entry] + extra_args, cwd=app_dir, env=env)
        if rc != 0:
            code_str = _format_exit_code(rc)
            print("\n[RVC Studio 安全模式] 异常退出（代码 %s），详细日志见 rvc_studio_qt_error.log" % code_str)
            tail = _read_recent_error_tail(app_dir, t0)
            if tail:
                print("--- 最近错误日志 ---\n%s\n--------------------" % tail)
            return 1
        return 0

    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    pyw = os.path.join(py_dir, "pythonw.exe")
    if os.path.isfile(pyw):
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            proc = subprocess.Popen(
                [pyw, "-X", "utf8", entry] + extra_args,
                cwd=app_dir, env=env, creationflags=flags, close_fds=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            for _ in range(8):
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        code_str = _format_exit_code(rc)
                        tail = _read_recent_error_tail(app_dir, t0, max_lines=10)
                        msg = (
                            "RVC Studio 启动后立即异常退出（代码 %s）。\n\n"
                            "请双击 go-rvc-studio-qt-safe.bat 查看完整终端报错，或检查 rvc_studio_qt_error.log。"
                            % code_str
                        )
                        if tail:
                            msg += "\n\n最近错误日志：\n" + tail
                        print("[RVC Studio] " + msg)
                        _msgbox("RVC Studio 启动失败", msg)
                        return 1
                    return 0
                time.sleep(0.1)
            return 0
        except OSError as exc:
            msg = "无法拉起图形界面进程（%s）：%s" % (pyw, exc)
            print("[RVC Studio] " + msg)
            _msgbox("RVC Studio 启动失败", msg)
            return 1
    rc = subprocess.call([sys.executable, "-X", "utf8", entry] + extra_args, cwd=app_dir, env=env)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
