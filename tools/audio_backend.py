"""在第一次导入 sounddevice 时选择 Windows 音频后端，不在运行中切换 DLL。"""
import importlib
import json
import os
from pathlib import Path
import sys


def asio_rates(preferred, default):
    """一些虚拟驱动枚举出的默认值与混音器的当前工作频率不同。"""
    return tuple(dict.fromkeys((int(preferred), int(default), 48000, 44100)))


class AudioDeviceError(ValueError):
    """可以在音频设备页直接解决的异常。"""


def device_error_code(exc):
    """按 PortAudio 数字错误码判断，也保留驱动包装异常的原因。"""
    err = exc
    for _ in range(4):
        if err is None:
            break
        if len(err.args) > 1:
            code = err.args[1]
            if isinstance(code, int) and -10000 <= code <= -9900:
                return code
        err = err.__cause__
    return None


def device_error_message(exc, host, mic, output):
    code = device_error_code(exc)
    if isinstance(exc, AudioDeviceError):
        reason = str(exc)
    elif code is not None or isinstance(exc, sd.PortAudioError):
        reason = {
            -10000: "音频服务未初始化。请重载设备列表，仍失败时重启程序。",
            -9999: "系统音频驱动返回异常。请检查麦克风权限、独占占用和声卡驱动。",
            -9998: "设备不支持当前声道组合。请检查声卡通道设置，或改用单声道、立体声。",
            -9997: "输入与输出没有可用的共同采样率。",
            -9996: "音频设备已失效或编号发生变化。请检查设备连接、是否已启用，以及虚拟声卡是否已启动。",
            -9994: "设备不支持当前音频格式。请检查声卡格式和共享模式设置。",
            -9993: "输入和输出无法配对。请在同一音频接口下重新选择两端设备。",
            -9985: "设备暂时不可用。请关闭独占声卡的其他程序，检查麦克风权限及虚拟声卡状态。",
        }.get(code, "无法打开音频流。请检查设备连接、驱动、麦克风权限和其他程序的占用。")
        if code == -9997:
            interface = (host or "").upper()
            if "ASIO" in interface:
                reason = "ASIO 驱动拒绝当前采样率。请在驱动面板选择支持的采样率，再选择「使用设备采样率」。"
            else:
                reason += "先保持当前接口，选择两端都支持的采样率后重试。若仍失败，可"
                reason += (
                    "在「设备类型」改用 MME 试试。" if "WASAPI" in interface
                    else "改用 Windows WASAPI，取消勾选「独占 WASAPI 设备」。"
                )
                reason += "蓝牙耳麦的录音端可能固定在 16000 Hz。可改用电脑或 USB 麦克风，耳机只用来监听。"
    else:
        return None
    if code is not None:
        reason += "（错误码 %d）" % code
    return "%s\n\n接口  %s\n输入  %s\n输出  %s\n\n请在设备页点击「重载设备列表」，确认选择后重新启动变声。" % (
        reason, host or "未选择", mic or "未选择", output or "未选择",
    )


def invalid_sample_rate(exc):
    # PortAudio paInvalidSampleRate。设备忙、断线、通道错误均不重试。
    return device_error_code(exc) == -9997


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
