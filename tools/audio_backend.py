"""在第一次导入 sounddevice 时选择 Windows 音频后端，不在运行中切换 DLL。"""
import importlib
import json
import os
from pathlib import Path
import sys


def asio_rates(preferred, default):
    """一些虚拟驱动枚举出的默认值与混音器的当前工作频率不同。"""
    return tuple(dict.fromkeys((int(preferred), int(default), 48000, 44100)))


def invalid_sample_rate(exc):
    # PortAudio paInvalidSampleRate。设备忙、断线、通道错误均不重试。
    return any(err is not None and len(err.args) > 1 and err.args[1] == -9997
               for err in (exc, exc.__cause__))


def _read_preferences(path):
    for candidate in (path, path.with_suffix(path.suffix + ".bak")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if isinstance(data, dict):
            return data.get("enable_asio") is True, str(data.get("host", "")).strip().upper() == "ASIO"
    return False, False


def _load_sounddevice(enable, safe):
    # sounddevice 0.5.x 按环境变量是否存在判断。"0" 也会启用 ASIO。
    # 仅在导入时设置，避免把选择泄漏给更新、重启和其他子进程。
    key = "SD_ENABLE_ASIO"
    previous = os.environ.get(key)
    try:
        if safe:
            os.environ.pop(key, None)
        elif enable:
            os.environ[key] = "1"
        try:
            return importlib.import_module("sounddevice"), ""
        except (OSError, ImportError, RuntimeError) as exc:
            if key not in os.environ:
                raise
            os.environ.pop(key)
            return importlib.import_module("sounddevice"), str(exc)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


_settings = Path(__file__).resolve().parents[1] / "rvc_studio_qt_settings.json"
ASIO_ENABLED, ASIO_SAVED_HOST = _read_preferences(_settings)
ASIO_EXTERNAL = "SD_ENABLE_ASIO" in os.environ
ASIO_SAFE = os.environ.get("RVC_DISABLE_ASIO") == "1"
sd, ASIO_ERROR = _load_sounddevice(sys.platform == "win32" and ASIO_ENABLED, ASIO_SAFE)
