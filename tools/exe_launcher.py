# -*- coding: utf-8 -*-
"""RVC Studio 轻量 EXE 启动器（PyInstaller 入口，纯标准库）。

把 run.bat / go-rvc-studio-qt-safe.bat 的启动体验封装为带图标的
RVC Studio.exe（无黑框、可固定到任务栏）。它本身不打包 Python 运行时与
RVC 底座，仍使用 RVC 根目录下的 runtime\\python.exe 与 tools\\launcher.py。

参数：
- 无参数：等价双击 run.bat（无黑框启动）
- --safe：等价 go-rvc-studio-qt-safe.bat（保留控制台并关闭 CUDA Graph）
- 其余参数原样透传给 tools\\launcher.py / rvc_studio_qt.py
"""
import os
import subprocess
import sys
import time

APP_TITLE = "RVC Studio"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CREATE_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)


def _format_exit_code(rc):
    if rc < 0 or rc >= 0x80000000:
        return "%d (0x%08X)" % (rc, rc & 0xFFFFFFFF)
    return str(rc)


def _msgbox(title, text):
    if os.environ.get("RVC_NO_CRASH_POPUP") == "1":
        return
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, str(text), str(title), 0x10)
        except Exception:
            pass


def _fatal(text):
    _msgbox(APP_TITLE + " 启动失败", text)


def get_app_dir(frozen=None, executable=None, file_path=None):
    """冻结为 exe 时以 exe 所在目录为客户端目录；否则以仓库根目录为准。"""
    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    if frozen:
        executable = executable or sys.executable
        return os.path.dirname(os.path.abspath(executable))
    file_path = file_path or os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(file_path))


def find_rvc_root(app_dir, env_dir=None, isdir=os.path.isdir):
    """与 tools/launcher.py 一致：优先 RVC_DIR，其次本目录 / 上一级（需含 configs 与 assets）。"""
    if env_dir is None:
        env_dir = (os.environ.get("RVC_DIR") or "").strip()
    cands = []
    if env_dir:
        cands.append(env_dir)
    cands.extend((app_dir, os.path.dirname(app_dir)))
    for cand in cands:
        if cand and isdir(os.path.join(cand, "configs")) and isdir(os.path.join(cand, "assets")):
            return cand
    return None


def find_python(app_dir, rvc_root, env_dir=None, isfile=os.path.isfile, isdir=os.path.isdir, which=None):
    """按 run.bat 相同优先级定位 runtime\\python.exe，最后回退系统 Python（过滤 WindowsApps 存根）。"""
    if env_dir is None:
        env_dir = (os.environ.get("RVC_DIR") or "").strip()
    cands = []
    if env_dir:
        cands.append(os.path.join(env_dir, "runtime", "python.exe"))
    if rvc_root:
        cands.append(os.path.join(rvc_root, "runtime", "python.exe"))
    cands.append(os.path.join(app_dir, "runtime", "python.exe"))
    parent = os.path.dirname(app_dir)
    if isdir(os.path.join(parent, "configs")):
        cands.append(os.path.join(parent, "runtime", "python.exe"))
    for cand in cands:
        if cand and isfile(cand):
            return cand
    if which is None:
        from shutil import which as _which
        which = _which
    for name in ("python", "python3"):
        p = which(name)
        if p and "windowsapps" not in p.lower() and isfile(p):
            return p
    return None


def build_launch_plan(python_exe, app_dir, extra_args=(), has_launcher=None, isfile=os.path.isfile):
    """构造启动命令与 Windows creationflags；有 tools/launcher.py 时优先复用统一启动器。"""
    args = list(extra_args or ())
    safe = "--safe" in args
    launcher_path = os.path.join(app_dir, "tools", "launcher.py")
    if has_launcher is None:
        has_launcher = isfile(launcher_path)
    if has_launcher:
        cmd = [python_exe, "-X", "utf8", launcher_path] + args
        return cmd, (CREATE_NEW_CONSOLE if safe else CREATE_NO_WINDOW)
    entry = os.path.join(app_dir, "rvc_studio_qt.py")
    if safe:
        clean_args = [a for a in args if a != "--safe"]
        return [python_exe, "-X", "utf8", entry] + clean_args, CREATE_NEW_CONSOLE
    pyw = os.path.join(os.path.dirname(os.path.abspath(python_exe)), "pythonw.exe")
    runner = pyw if isfile(pyw) else python_exe
    return [runner, "-X", "utf8", entry] + args, CREATE_NO_WINDOW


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


def main(argv=None):
    raw_args = list(sys.argv[1:] if argv is None else argv)
    safe = "--safe" in raw_args
    app_dir = get_app_dir()
    rvc_root = find_rvc_root(app_dir)
    entry = os.path.join(app_dir, "rvc_studio_qt.py")
    if not os.path.isfile(entry):
        _fatal("未找到核心文件 rvc_studio_qt.py，请重新解压完整发布包。")
        return 1
    if rvc_root is None:
        _fatal(
            "未在当前目录、上一级目录或 RVC_DIR 中找到原版 RVC 的 configs / assets 目录。\n\n"
            "当前目录：%s\n\n"
            "请将 RVC Studio 全部文件直接平铺覆盖进原版 RVC 根目录（与 runtime、assets、configs 同级）。" % app_dir
        )
        return 1
    python_exe = find_python(app_dir, rvc_root)
    if not python_exe:
        _fatal(
            "未找到 Python。\n\n"
            "请将 RVC Studio 全部文件直接平铺覆盖进原版 RVC 根目录（与 runtime、assets、configs 同级），"
            "或确认系统 PATH 中已有可用的 Python。"
        )
        return 1

    env = os.environ.copy()
    if not (env.get("RVC_DIR") or "").strip():
        env["RVC_DIR"] = rvc_root
    # 统一由 exe 弹出最终错误框，避免与 tools/launcher.py 重复弹窗
    env["RVC_NO_CRASH_POPUP"] = "1"

    launcher_path = os.path.join(app_dir, "tools", "launcher.py")
    use_launcher = os.path.isfile(launcher_path)
    cmd, flags = build_launch_plan(python_exe, app_dir, raw_args, has_launcher=use_launcher)
    win_flags = flags if sys.platform == "win32" else 0
    t0 = time.time()

    try:
        if safe:
            rc = subprocess.call(cmd, cwd=app_dir, env=env, creationflags=win_flags)
            if rc != 0:
                msg = "RVC Studio 安全模式异常退出（代码 %s）。" % _format_exit_code(rc)
                tail = _read_recent_error_tail(app_dir, t0)
                if tail:
                    msg += "\n\n最近错误日志：\n" + tail
                _fatal(msg)
                return 1
            return 0
        if not use_launcher:
            proc = subprocess.Popen(
                cmd, cwd=app_dir, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True, creationflags=win_flags,
            )
            for _ in range(8):
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        msg = "RVC Studio 启动后立即异常退出（代码 %s）。" % _format_exit_code(rc)
                        tail = _read_recent_error_tail(app_dir, t0)
                        if tail:
                            msg += "\n\n最近错误日志：\n" + tail
                        _fatal(msg)
                        return 1
                    return 0
                time.sleep(0.1)
            return 0
        proc = subprocess.run(
            cmd, cwd=app_dir, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            creationflags=win_flags,
        )
    except OSError as exc:
        _fatal("无法拉起启动进程（%s）：%s" % (python_exe, exc))
        return 1

    if proc.returncode != 0:
        output = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        lines = [ln for ln in output.splitlines() if ln.strip()][-16:]
        tail = "\n".join(lines) or _read_recent_error_tail(app_dir, t0)
        msg = "RVC Studio 启动失败（代码 %s）。" % _format_exit_code(proc.returncode)
        if tail:
            msg += "\n\n最近输出：\n" + tail
        _fatal(msg)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
