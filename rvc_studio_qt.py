#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVC STUDIO · PySide6 客户端（靛蓝瓷设计 token，已接 rvc_engine）。

设计 token 来自歸藏 guizang-design：
  paper #f1f3f5 / ink #0a1f3d / accent #315d93 / line #d8dde3
"""
import glob
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from logging.handlers import RotatingFileHandler

ERROR_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "rvc_studio_qt_error.log")


def _show_fatal_dialog(title, message):
    """在 pythonw 无黑框环境下弹出中文报错提示，避免无声闪退。"""
    try:
        if sys.stderr is not None:
            sys.stderr.write("%s\n%s\n" % (title, message))
    except Exception:
        pass
    if os.environ.get("RVC_NO_CRASH_POPUP") == "1":
        return
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, str(message), str(title), 0x10)
        except Exception:
            pass


try:
    import numpy as np
    from PySide6.QtCore import (
        QAbstractNativeEventFilter, QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRectF, QSize, Qt,
        QThread, QTimer, QUrl, QVariantAnimation, Signal,
    )
    from PySide6.QtGui import (
        QColor, QCursor, QDesktopServices, QFont, QFontMetrics, QIcon, QImage, QKeySequence, QPainter,
        QPainterPath, QPalette, QPen, QPixmap, QPolygonF, QRadialGradient,
    )
    from PySide6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QButtonGroup,
        QCheckBox,
        QComboBox,
        QDialog,
        QFileDialog,
        QFrame,
        QGraphicsDropShadowEffect,
        QGridLayout,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMenu,
        QMessageBox,
        QPlainTextEdit,
        QPushButton,
        QRadioButton,
        QScrollArea,
        QSizeGrip,
        QSizePolicy,
        QSlider,
        QStackedWidget,
        QSystemTrayIcon,
        QVBoxLayout,
        QWidget,
    )
except Exception as _boot_exc:
    _tb = traceback.format_exc()
    try:
        with open(ERROR_LOG, "a", encoding="utf-8") as _ef:
            _ef.write("\n=== %s (BOOT IMPORT) ===\n%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), _tb))
    except Exception:
        pass
    _py_exe = sys.executable or r"runtime\python.exe"
    if isinstance(_boot_exc, ModuleNotFoundError) and "PySide6" in str(_boot_exc):
        _hint = (
            "当前 RVC 内置 Python 环境尚未安装 PySide6，无法打开界面。\n\n"
            "当前解释器：%s\n\n"
            "请在 RVC 根目录打开命令行执行：\n"
            "\"%s\" -m pip install PySide6\n\n"
            "（注意：直接运行全局 pip install PySide6 会装到系统 Python，RVC 内置环境读不到。）"
            % (_py_exe, _py_exe)
        )
    else:
        _hint = (
            "启动依赖加载失败：%s\n\n"
            "当前解释器：%s\n"
            "详细日志已写入：%s\n\n"
            "可双击 go-rvc-studio-qt-safe.bat 查看完整报错。"
            % (_boot_exc, _py_exe, ERROR_LOG)
        )
    _show_fatal_dialog("RVC Studio 启动失败", _hint)
    sys.exit(1)


def _install_early_excepthook():
    """在模块顶层就挂载未捕获异常日志，防止 main() 之前出错无声闪退。"""
    def _hook(exc_type, exc, tb):
        try:
            with open(ERROR_LOG, "a", encoding="utf-8") as f:
                f.write("\n=== %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
                traceback.print_exception(exc_type, exc, tb, file=f)
        except Exception:
            pass
        is_windowless = (sys.stderr is None) or (
            os.path.basename(sys.executable or "").lower() == "pythonw.exe"
        )
        if is_windowless and not issubclass(exc_type, KeyboardInterrupt):
            _show_fatal_dialog(
                "RVC Studio 启动或运行异常",
                "%s: %s\n\n完整报错日志已写入：\n%s\n\n可双击 go-rvc-studio-qt-safe.bat 排查。"
                % (exc_type.__name__, exc, ERROR_LOG),
            )
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = _hook


_install_early_excepthook()

def _detect_rvc_dir():
    """优先 RVC_DIR 环境变量，其次脚本所在目录/上一级（需含 assets 与 configs）。"""
    env = os.environ.get("RVC_DIR", "").strip()
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (here, os.path.dirname(here)):
        if os.path.isdir(os.path.join(candidate, "assets")) and os.path.isdir(
            os.path.join(candidate, "configs")
        ):
            return candidate
    return here


APP_DIR = os.path.dirname(os.path.abspath(__file__))
RVC_DIR = _detect_rvc_dir()
WEIGHTS_DIR = os.path.join(RVC_DIR, "assets", "weights")
LOGS_DIR = os.path.join(RVC_DIR, "logs")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
SETTINGS_PATH = os.path.join(APP_DIR, "rvc_studio_qt_settings.json")
BUFFER_KEYS = {"block_time", "crossfade_length", "extra_time", "lookahead_time", "output_cushion_ms"}
LAYOUT_MODES = ("classic", "modern")


def _read_layout_pref():
    """启动建界面前先读布局偏好（classic 原布局 / modern 新布局），默认保持原布局。"""
    for candidate in (SETTINGS_PATH, SETTINGS_PATH + ".bak"):
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                mode = str(data.get("layout_mode") or "classic")
                return mode if mode in LAYOUT_MODES else "classic"
        except Exception:
            continue
    return "classic"

APP_LOG = os.path.join(LOGS_DIR, "rvc_studio_app.log")
LOGGER = logging.getLogger("rvc_studio")
LOGGER.setLevel(logging.INFO)
if not LOGGER.handlers:
    try:
        _handler = RotatingFileHandler(APP_LOG, maxBytes=2 * 1024 * 1024,
                                       backupCount=3, encoding="utf-8")
        _handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(_handler)
    except Exception:
        logging.basicConfig(level=logging.WARNING)
        LOGGER.exception("failed to initialize rotating application log")
if RVC_DIR not in sys.path:
    sys.path.insert(0, RVC_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
from tools.voice_presets import VOICE_PRESET_KEYS, preset_name, read_named_presets
from tools.config_diagnostics import ConfigDiagnostics
from tools.engine_modes import CHOICES, STUDIO, NATIVE, available_studio_pitch, preferences

try:
    if os.path.isdir(RVC_DIR) and os.path.abspath(os.getcwd()) != os.path.abspath(RVC_DIR):
        os.chdir(RVC_DIR)
except Exception:
    pass

THEMES = {
    "light": {
        "PAPER": "#F7F6F2", "SIDEBAR": "#F1EFEA", "CARD": "#FFFFFF", "SUBTILE": "#F7F6F2",
        "INK": "#18181B", "SECOND": "#52525B", "HELPER": "#78756E",
        "LINE": "#E5E3DC", "SHELL_BD": "#DDDAD1", "SUB_BD": "#ECEAE3",
        "TRACK": "#E6E4DD", "HOVER": "#E9E6DF", "BORDER_HI": "#B8B4AA",
        "GREEN": "#15803D", "GREEN_BTN": "#15803D", "GREEN_HV": "#166534", "GREEN_BG": "#DCFCE7",
        "GREEN_BD": "#BBF7D0", "WAVE_ACT_BG": "#F3FAF5", "WAVE_IDLE": "#B8B4AA",
        "WAVE_GRID1": "#EFECE4", "WAVE_GRID2": "#F4F2EC", "WAVE_MID": "#E2DFD7",
        "AMBER": "#B45309", "DIS_BG": "#CFCBC2", "DIS_FG": "#FFFFFF",
        "RUN_BG": "#18181B", "RUN_HV": "#27272A", "RUN_FG": "#FFFFFF", "RUN_BD": "#18181B",
        "SEL_BG": "#18181B", "SEL_FG": "#FFFFFF", "SEL_BD": "#18181B", "TICK": "#FFFFFF",
        "CLS_BG": "#FEE2E2", "CLS_FG": "#B91C1C", "SCROLL": "#D6D3CA",
        "MET_IN": "#78756E",
    },
    "dark": {
        "PAPER": "#161618", "SIDEBAR": "#111113", "CARD": "#1D1D21", "SUBTILE": "#151518",
        "INK": "#ECECEF", "SECOND": "#A1A1AA", "HELPER": "#767680",
        "LINE": "#2B2B31", "SHELL_BD": "#32323A", "SUB_BD": "#25252B",
        "TRACK": "#2C2C33", "HOVER": "#25252B", "BORDER_HI": "#464650",
        "GREEN": "#22C55E", "GREEN_BTN": "#16A34A", "GREEN_HV": "#15803D", "GREEN_BG": "#132A1C",
        "GREEN_BD": "#1F4D30", "WAVE_ACT_BG": "#12231A", "WAVE_IDLE": "#52525B",
        "WAVE_GRID1": "#242429", "WAVE_GRID2": "#1F1F24", "WAVE_MID": "#2F2F36",
        "AMBER": "#FBBF24", "DIS_BG": "#2A2A31", "DIS_FG": "#71717A",
        "RUN_BG": "#2A2A32", "RUN_HV": "#35353F", "RUN_FG": "#ECECEF", "RUN_BD": "#40404B",
        "SEL_BG": "#282830", "SEL_FG": "#FFFFFF", "SEL_BD": "#3D3D48", "TICK": "#111113",
        "CLS_BG": "#3F1518", "CLS_FG": "#F87171", "SCROLL": "#383842",
        "MET_IN": "#A1A1AA",
    },
}
T = dict(THEMES["light"])
PAPER, SIDEBAR, INK, ACCENT, ACCENT_DARK = T["PAPER"], T["SIDEBAR"], T["INK"], T["INK"], "#27272A"
LINE, TRACK, SECOND, HELPER, WHITE = T["LINE"], T["TRACK"], T["SECOND"], T["HELPER"], T["CARD"]
GREEN, GREEN_BG, AMBER = T["GREEN"], T["GREEN_BG"], T["AMBER"]


def build_qss(t, tick_path, arrow_path=""):
    tick = tick_path.replace("\\", "/")
    arrow = arrow_path.replace("\\", "/") if arrow_path else ""
    arrow_rule = (
        f'QComboBox::down-arrow {{ image: url({arrow}); width: 10px; height: 10px; }}'
        if arrow else ""
    )
    return f"""
QWidget {{
    background: {t["PAPER"]};
    color: {t["INK"]};
    font-family: "Microsoft YaHei UI", "Segoe UI";
    font-size: 12px;
}}
QLabel {{ background: transparent; }}
QWidget#winRoot, QWidget#titleBar, QWidget#transparentBox, QWidget#themeOverlay {{ background: transparent; }}
QToolTip {{
    background: {t["CARD"]};
    color: {t["INK"]};
    border: 1px solid {t["LINE"]};
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
}}
QFrame#appShell {{
    background: {t["PAPER"]};
    border: 1px solid {t["SHELL_BD"]};
    border-radius: 16px;
}}
QWidget#rightPane {{
    background: {t["PAPER"]};
    border-top-right-radius: 15px;
    border-bottom-right-radius: 15px;
}}
QFrame#sidebar {{
    background: {t["SIDEBAR"]};
    border-right: 1px solid {t["LINE"]};
    border-top-left-radius: 15px;
    border-bottom-left-radius: 15px;
}}
QFrame#divider {{ background: {t["LINE"]}; }}
QFrame#miniShell {{
    background: {t["CARD"]};
    border: 1px solid {t["SHELL_BD"]};
    border-radius: 14px;
}}
QFrame#segWrap {{
    background: {t["SIDEBAR"]};
    border: 1px solid {t["LINE"]};
    border-radius: 9px;
}}
QPushButton#winCtrl {{
    background: transparent;
    color: {t["HELPER"]};
    border: none;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#winCtrl:hover {{ background: {t["HOVER"]}; color: {t["INK"]}; }}
QPushButton#winClose {{
    background: transparent;
    color: {t["HELPER"]};
    border: none;
    border-radius: 7px;
    font-size: 14px;
    font-weight: 600;
}}
QPushButton#winClose:hover {{ background: {t["CLS_BG"]}; color: {t["CLS_FG"]}; }}
QFrame#card {{
    background: {t["CARD"]};
    border: 1px solid {t["LINE"]};
    border-radius: 14px;
}}
QFrame#subTile {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["SUB_BD"]};
    border-radius: 10px;
}}
QLabel#brandTitle {{ color: {t["INK"]}; font-size: 16px; font-weight: 700; }}
QLabel#heroModel {{ color: {t["INK"]}; font-size: 14px; font-weight: 700; }}
QLabel#metricVal {{ color: {t["INK"]}; font-family: Consolas; font-size: 14px; font-weight: 600; }}
QLabel#miniPitch {{ color: {t["INK"]}; font-family: Consolas; font-size: 11px; font-weight: 600; border: none; }}
QLabel#miniTiny {{ color: {t["HELPER"]}; font-size: 10px; border: none; }}
QLabel#sideStat {{ color: {t["HELPER"]}; font-family: Consolas; font-size: 11px; padding-left: 2px; }}
QLabel#amberHint {{ color: {t["AMBER"]}; font-size: 11px; font-weight: 600; }}
QLabel#greenHint {{ color: {t["GREEN"]}; font-size: 11px; font-weight: 600; }}
QLabel#cardTitle {{ color: {t["INK"]}; font-size: 12px; font-weight: 600; }}
QLabel#sectionHint {{ color: {t["HELPER"]}; font-size: 11px; }}
QLabel#pageTitle {{ color: {t["HELPER"]}; font-size: 11px; font-weight: 600; }}
QLabel#fieldLabel {{ color: {t["SECOND"]}; font-size: 12px; }}
QLabel#bodyText {{ color: {t["SECOND"]}; font-size: 12px; }}
QLineEdit#valueEdit {{
    color: {t["INK"]};
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: 12px;
    font-weight: 600;
    background: transparent;
    border: none;
    padding: 0;
}}
QLineEdit#valueEdit:disabled, QComboBox:disabled, QCheckBox:disabled {{ color: {t["DIS_FG"]}; }}
QLabel#statusPill {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["LINE"]};
    border-radius: 11px;
    padding: 3px 10px;
    color: {t["SECOND"]};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#statusPill[state="active"] {{
    background: {t["GREEN_BG"]};
    border: 1px solid {t["GREEN_BD"]};
    color: {t["GREEN"]};
}}
QLabel#statusPill[state="standby"] {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["LINE"]};
    color: {t["HELPER"]};
}}
QLabel#statusPill[state="muted"] {{
    background: {t["CLS_BG"]};
    border: 1px solid {t["CLS_FG"]};
    color: {t["CLS_FG"]};
}}
QLabel#statusPill[state="raw"] {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["AMBER"]};
    color: {t["AMBER"]};
}}
QLabel#miniPtt {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["LINE"]};
    border-radius: 9px;
    padding: 2px 7px;
    color: {t["SECOND"]};
    font-size: 10px;
    font-weight: 600;
}}
QLabel#miniPtt[state="active"] {{
    background: {t["GREEN_BG"]};
    border: 1px solid {t["GREEN_BD"]};
    color: {t["GREEN"]};
}}
QLabel#miniPtt[state="standby"] {{
    color: {t["HELPER"]};
}}
QLabel#miniPtt[state="muted"] {{
    background: {t["CLS_BG"]};
    border: 1px solid {t["CLS_FG"]};
    color: {t["CLS_FG"]};
}}
QLabel#miniPtt[state="raw"] {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["AMBER"]};
    color: {t["AMBER"]};
}}
QLabel#hint {{ color: {t["HELPER"]}; font-size: 11px; }}
QLineEdit, QComboBox {{
    background: {t["CARD"]};
    border: 1px solid {t["LINE"]};
    border-radius: 9px;
    padding: 6px 10px;
    color: {t["INK"]};
    selection-background-color: {t["SEL_BG"]};
    selection-color: {t["SEL_FG"]};
}}
QComboBox:hover, QLineEdit:focus {{ border-color: {t["BORDER_HI"]}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
{arrow_rule}
QComboBox QAbstractItemView {{
    background: {t["CARD"]};
    border: 1px solid {t["LINE"]};
    selection-background-color: {t["HOVER"]};
    selection-color: {t["INK"]};
    color: {t["INK"]};
    outline: none;
}}
QMenu {{
    background: {t["CARD"]};
    border: 1px solid {t["SHELL_BD"]};
    border-radius: 11px;
    padding: 5px;
    color: {t["INK"]};
    font-size: 12px;
}}
QMenu::item {{
    padding: 6px 16px 6px 12px;
    border-radius: 7px;
    margin: 1px 0;
}}
QMenu::item:selected {{ background: {t["HOVER"]}; color: {t["INK"]}; }}
QMenu::separator {{
    height: 1px;
    background: {t["LINE"]};
    margin: 4px 6px;
}}
QFrame#trayShell {{
    background: {t["CARD"]};
    border: 1px solid {t["SHELL_BD"]};
    border-radius: 14px;
}}
QLabel#trayTitle {{ color: {t["INK"]}; font-size: 13px; font-weight: 700; }}
QLabel#traySub {{ color: {t["HELPER"]}; font-size: 11px; }}
QLabel#traySub[state="active"] {{ color: {t["GREEN"]}; font-weight: 600; }}
QLabel#traySub[state="muted"] {{ color: {t["CLS_FG"]}; font-weight: 600; }}
QLabel#traySub[state="raw"] {{ color: {t["AMBER"]}; font-weight: 600; }}
QLabel#traySection {{ color: {t["HELPER"]}; font-size: 10px; font-weight: 600; padding-left: 4px; }}
QPushButton#trayQuick {{
    background: {t["SUBTILE"]};
    color: {t["SECOND"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#trayQuick:hover {{ border-color: {t["BORDER_HI"]}; color: {t["INK"]}; background: {t["HOVER"]}; }}
QPushButton#trayQuick[state="muted"] {{
    background: {t["CLS_BG"]};
    color: {t["CLS_FG"]};
    border: 1px solid {t["CLS_FG"]};
}}
QPushButton#trayQuick[state="raw"] {{
    background: {t["SUBTILE"]};
    color: {t["AMBER"]};
    border: 1px solid {t["AMBER"]};
}}
QPushButton#trayItem {{
    background: transparent;
    color: {t["SECOND"]};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 6px 9px;
    text-align: left;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#trayItem:hover {{ background: {t["HOVER"]}; color: {t["INK"]}; }}
QPushButton#trayItem[active="true"] {{
    background: {t["SEL_BG"]};
    color: {t["SEL_FG"]};
    border: 1px solid {t["SEL_BD"]};
    font-weight: 600;
}}
QPushButton#trayDanger {{
    background: transparent;
    color: {t["HELPER"]};
    border: none;
    border-radius: 8px;
    padding: 6px 9px;
    text-align: left;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#trayDanger:hover {{ background: {t["CLS_BG"]}; color: {t["CLS_FG"]}; }}
QFrame#closeOpt {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["LINE"]};
    border-radius: 10px;
}}
QFrame#closeOpt:hover {{ border-color: {t["BORDER_HI"]}; background: {t["HOVER"]}; }}
QFrame#closeOpt[selected="true"] {{
    background: {t["CARD"]};
    border: 1.5px solid {t["INK"]};
}}
QLineEdit#modelSearch {{
    background: {t["CARD"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11px;
    color: {t["INK"]};
}}
QLineEdit#modelSearch:focus {{ border-color: {t["BORDER_HI"]}; }}
QComboBox#modelCatCombo {{
    background: {t["CARD"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 3px 24px 3px 9px;
    font-size: 11px;
    color: {t["SECOND"]};
    min-height: 20px;
}}
QComboBox#modelCatCombo:hover {{ border-color: {t["BORDER_HI"]}; color: {t["INK"]}; }}
QListWidget#dirList {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["LINE"]};
    border-radius: 10px;
    padding: 4px;
    outline: none;
    font-size: 11.5px;
}}
QListWidget#dirList::item {{
    padding: 6px 8px;
    border-radius: 7px;
    color: {t["INK"]};
}}
QListWidget#dirList::item:selected {{
    background: {t["SEL_BG"]};
    color: {t["SEL_FG"]};
    border: 1px solid {t["SEL_BD"]};
}}
QListWidget#modelList {{
    background: transparent;
    border: none;
    outline: none;
    font-size: 12px;
}}
QListWidget#modelList::item {{
    padding: 5px 9px;
    border-radius: 8px;
    color: {t["SECOND"]};
    margin-bottom: 1px;
}}
QListWidget#modelList::item:disabled {{
    color: {t["HELPER"]};
    font-size: 10px;
    padding: 6px 4px 2px 4px;
    background: transparent;
}}
QListWidget#modelList::item:hover:!disabled {{ background: {t["HOVER"]}; color: {t["INK"]}; }}
QListWidget#modelList::item:selected {{
    background: {t["SEL_BG"]};
    color: {t["SEL_FG"]};
    border: 1px solid {t["SEL_BD"]};
    font-weight: 600;
}}
QPushButton#primary {{
    background: {t["GREEN_BTN"]};
    color: #FFFFFF;
    border: none;
    border-radius: 11px;
    padding: 10px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#primary:hover {{ background: {t["GREEN_HV"]}; }}
QPushButton#primary:disabled {{ background: {t["DIS_BG"]}; color: {t["DIS_FG"]}; }}
QPushButton#primaryRunning {{
    background: {t["RUN_BG"]};
    color: {t["RUN_FG"]};
    border: 1px solid {t["RUN_BD"]};
    border-radius: 11px;
    padding: 9px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#primaryRunning:hover {{ background: {t["RUN_HV"]}; }}
QPushButton#navBtn {{
    background: transparent;
    color: {t["SECOND"]};
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 8px 11px;
    text-align: left;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#navBtn:hover {{ background: {t["HOVER"]}; color: {t["INK"]}; }}
QPushButton#navBtn[active="true"] {{
    background: {t["CARD"]};
    color: {t["INK"]};
    border: 1px solid {t["LINE"]};
    font-weight: 600;
}}
QPushButton#segBtn {{
    background: transparent;
    color: {t["HELPER"]};
    border: none;
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#segBtn:checked {{
    background: {t["CARD"]};
    color: {t["INK"]};
    border: 1px solid {t["SHELL_BD"]};
    font-weight: 600;
}}
QPushButton#ghost {{
    background: {t["CARD"]};
    color: {t["INK"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
}}
QPushButton#ghost:hover {{ border-color: {t["BORDER_HI"]}; background: {t["HOVER"]}; }}
QPushButton#muteBtn {{
    background: {t["CARD"]};
    color: {t["SECOND"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#muteBtn:hover {{ border-color: {t["BORDER_HI"]}; color: {t["INK"]}; background: {t["HOVER"]}; }}
QPushButton#muteBtn[muted="true"] {{
    background: {t["CLS_BG"]};
    color: {t["CLS_FG"]};
    border: 1px solid {t["CLS_FG"]};
}}
QPushButton#auditionBtn {{
    background: {t["CARD"]};
    color: {t["SECOND"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#auditionBtn:hover {{ border-color: {t["BORDER_HI"]}; color: {t["INK"]}; background: {t["HOVER"]}; }}
QPushButton#auditionBtn[state="rec"] {{
    background: {t["GREEN_BG"]};
    color: {t["GREEN"]};
    border: 1px solid {t["GREEN_BD"]};
}}
QPushButton#auditionBtn[state="play"] {{
    background: {t["SUBTILE"]};
    color: {t["INK"]};
    border: 1px solid {t["BORDER_HI"]};
}}
QPushButton#calibBtn {{
    background: {t["GREEN_BG"]};
    color: {t["GREEN"]};
    border: 1px solid {t["GREEN_BD"]};
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#calibBtn:hover {{ background: {t["GREEN_BTN"]}; color: #FFFFFF; border-color: {t["GREEN_BTN"]}; }}
QFrame#calibDrop {{
    background: {t["SUBTILE"]};
    border: 1.5px dashed {t["BORDER_HI"]};
    border-radius: 11px;
}}
QFrame#calibDrop[drag="true"] {{
    background: {t["GREEN_BG"]};
    border: 1.5px solid {t["GREEN"]};
}}
QFrame#calibPrompt {{
    background: {t["CARD"]};
    border: 1px solid {t["LINE"]};
    border-radius: 9px;
}}
QLabel#calibBadge {{
    background: {t["CARD"]};
    color: {t["SECOND"]};
    border: 1px solid {t["LINE"]};
    border-radius: 6px;
    padding: 1px 7px;
    font-size: 10.5px;
    font-weight: 600;
}}
QLabel#calibBadgeAccent {{
    background: {t["GREEN_BG"]};
    color: {t["GREEN"]};
    border: 1px solid {t["GREEN_BD"]};
    border-radius: 6px;
    padding: 1px 7px;
    font-size: 10.5px;
    font-weight: 700;
}}
QProgressBar#calibProgress {{
    background: {t["TRACK"]};
    border: none;
    border-radius: 3px;
}}
QProgressBar#calibProgress::chunk {{
    background: {t["GREEN_BTN"]};
    border-radius: 3px;
}}
QPushButton#hotkeyBtn {{
    background: {t["SUBTILE"]};
    color: {t["INK"]};
    border: 1px solid {t["LINE"]};
    border-radius: 8px;
    padding: 5px 12px;
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: 11px;
    font-weight: 600;
    min-width: 118px;
}}
QPushButton#hotkeyBtn:hover {{ border-color: {t["BORDER_HI"]}; background: {t["HOVER"]}; }}
QPushButton#hotkeyBtn[recording="true"] {{
    border: 1px solid {t["GREEN"]};
    color: {t["GREEN"]};
}}
QPushButton#miniStep {{
    background: {t["SIDEBAR"]};
    color: {t["INK"]};
    border: 1px solid {t["LINE"]};
    border-radius: 6px;
    padding: 2px 7px;
    font-weight: 600;
}}
QPushButton#miniStep:hover {{ background: {t["HOVER"]}; }}
QPushButton#miniRoute {{
    background: {t["SIDEBAR"]};
    border: 1px solid {t["LINE"]};
    border-radius: 6px;
    color: {t["INK"]};
    padding: 0;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#miniRoute:hover {{ border-color: {t["BORDER_HI"]}; }}
QPushButton#miniRoute[route="raw"] {{
    background: {t["SUBTILE"]};
    border-color: {t["AMBER"]};
    color: {t["AMBER"]};
}}
QPushButton#miniRoute[route="raw"]:hover, QPushButton#miniRoute:pressed {{ background: {t["HOVER"]}; }}
QCheckBox, QRadioButton {{ background: transparent; color: {t["INK"]}; spacing: 7px; }}
QCheckBox::indicator {{
    width: 14px; height: 14px;
    border: 1px solid {t["BORDER_HI"]};
    border-radius: 4px;
    background: {t["CARD"]};
}}
QCheckBox::indicator:hover {{ border-color: {t["INK"]}; }}
QCheckBox::indicator:checked {{
    background: {t["INK"]};
    border-color: {t["INK"]};
    image: url({tick});
}}
QCheckBox#singingC:disabled {{ color: {t["HELPER"]}; }}
QCheckBox#singingC::indicator:disabled:checked {{
    background: {t["HELPER"]};
    border-color: {t["HELPER"]};
}}
QRadioButton::indicator {{
    width: 14px; height: 14px;
    border: 1px solid {t["BORDER_HI"]};
    border-radius: 8px;
    background: {t["CARD"]};
}}
QRadioButton::indicator:hover {{ border-color: {t["INK"]}; }}
QRadioButton::indicator:checked {{
    width: 8px; height: 8px;
    border: 4px solid {t["INK"]};
    border-radius: 8px;
    background: {t["CARD"]};
}}
QPlainTextEdit {{
    background: {t["SUBTILE"]};
    border: 1px solid {t["LINE"]};
    border-radius: 10px;
    color: {t["SECOND"]};
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: 11px;
    padding: 6px;
}}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {t["SCROLL"]};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: {t["BORDER_HI"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}
/* ---------- 新布局（modern）专属样式，仅作用于带 modern 属性的控件 ---------- */
QListWidget#modelList[modern="true"]::item:selected {{
    background: {t["CARD"]};
    color: {t["INK"]};
    border: 1px solid {t["LINE"]};
    font-weight: 600;
}}
QPushButton#navBtn[modern="true"] {{
    padding: 6px 10px;
}}
QPushButton#primary[modern="true"]:disabled {{
    background: {t["TRACK"]};
    color: {t["SECOND"]};
    border: 1px solid {t["LINE"]};
}}
QLabel#indexPill {{
    background: {t["SUBTILE"]};
    color: {t["HELPER"]};
    border: 1px solid {t["LINE"]};
    border-radius: 7px;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#indexPill[state="on"] {{
    background: {t["GREEN_BG"]};
    color: {t["GREEN"]};
    border-color: {t["GREEN_BD"]};
}}
QPushButton#linkBtn {{
    background: transparent;
    border: none;
    color: {t["SECOND"]};
    font-size: 11px;
    padding: 2px 4px;
}}
QPushButton#linkBtn:hover {{ color: {t["INK"]}; text-decoration: underline; }}
QLabel#meterTag {{ color: {t["HELPER"]}; font-size: 11px; }}
QLabel#meterDb {{ color: {t["SECOND"]}; font-family: Consolas; font-size: 11px; }}
QLabel#customTag {{
    color: {t["AMBER"]};
    font-size: 11px;
    padding: 0 4px;
}}
"""


def set_widget_prop(widget, prop, val):
    if widget.property(prop) == val:
        return
    widget.setProperty(prop, val)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _safe_update_widget(widget):
    """兼容 PySide6 6.8+：QAbstractItemView.update(QModelIndex) 遮蔽了无参 QWidget.update()。"""
    if isinstance(widget, QAbstractItemView):
        vp = widget.viewport()
        if vp is not None:
            QWidget.update(vp)
    QWidget.update(widget)


_RE_FILENAME_PITCH = re.compile(r"(?:^|_)p([+-]?\d+)(?:$|(?=_e\d+_s\d+$))", re.IGNORECASE)


def _parse_filename_pitch(model_name):
    stem = os.path.splitext(os.path.basename(model_name or ""))[0]
    m = _RE_FILENAME_PITCH.search(stem)
    if not m:
        return None
    try:
        return max(-24, min(24, int(m.group(1))))
    except ValueError:
        return None


class DesignSlider(QSlider):
    """扁平轨道 + 强调色填充 + 描边圆钮；bipolar=True 时从中心填充。"""

    def __init__(self, lo, hi, val, bipolar=False, flush=False):
        super().__init__(Qt.Horizontal)
        self.setRange(lo, hi)
        self.setValue(val)
        self.bipolar = bipolar
        self.flush = bool(flush)
        self._hover = False
        self._wheel_acc = 0
        self.setFixedHeight(26)
        self.setCursor(Qt.PointingHandCursor)

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self._wheel_acc = 0
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if not self.isEnabled():
            event.ignore()
            return
        ad = event.angleDelta()
        dy = ad.y() if ad.y() != 0 else ad.x()
        if dy == 0:
            event.ignore()
            return
        if (dy > 0 and self._wheel_acc < 0) or (dy < 0 and self._wheel_acc > 0):
            self._wheel_acc = 0
        self._wheel_acc += dy
        notches = int(self._wheel_acc / 120)
        if notches != 0:
            self._wheel_acc -= notches * 120
            step = max(1, self.singleStep())
            nxt = max(self.minimum(), min(self.maximum(), self.value() + notches * step))
            if nxt != self.value():
                self.setValue(nxt)
        event.accept()

    def paintEvent(self, _event):
        try:
            self._paint()
        except Exception:
            pass

    def _paint(self):
        p = QPainter(self)
        try:
            self._paint_body(p)
        finally:
            if p.isActive():
                p.end()

    def _paint_body(self, p):
        if not self.isEnabled():
            p.setOpacity(0.36)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cy = h / 2.0
        if self.flush:
            # 轨道左右贴齐上方标签与右侧数值，圆钮中心留 8px 防止裁切
            left, right = 8.0, max(9.0, w - 8.0)
            track_l, track_r = 2.0, max(4.0, w - 2.0)
        else:
            left, right = 11.0, w - 11.0
            track_l, track_r = left, right
        span = max(1.0, right - left)
        rng = max(1, self.maximum() - self.minimum())
        ratio = (self.value() - self.minimum()) / rng
        pos = left + span * ratio

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T["TRACK"]))
        p.drawRoundedRect(QRectF(track_l, cy - 2.0, max(1.0, track_r - track_l), 4.0), 2.0, 2.0)

        start = left + span / 2.0 if self.bipolar else track_l
        p.setBrush(QColor(T["INK"]))
        if abs(pos - start) > 0.5:
            x0, x1 = sorted((start, pos))
            p.drawRoundedRect(QRectF(x0, cy - 2.0, x1 - x0, 4.0), 2.0, 2.0)

        radius = 7.0 if not self._hover else 7.8
        p.setPen(QPen(QColor(T["CARD"]), 2.0))
        p.setBrush(QColor(T["INK"]))
        p.drawEllipse(QRectF(pos - radius, cy - radius, radius * 2, radius * 2))


def make_tick_icon(path, color="#FFFFFF"):
    from PySide6.QtCore import QPointF

    img = QImage(14, 14, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(2.0)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPolyline([QPointF(3.0, 7.4), QPointF(6.0, 10.4), QPointF(11.0, 4.4)])
    p.end()
    img.save(path)
    return path


def make_arrow_icon(path, color="#78756E"):
    img = QImage(12, 12, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(1.7)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPolyline([QPointF(2.5, 4.3), QPointF(6.0, 7.8), QPointF(9.5, 4.3)])
    p.end()
    img.save(path)
    return path


def make_nav_icon(kind, color):
    """新布局侧栏导航矢量小图标（2x 像素密度绘制，随主题色实时更新）。"""
    pm = QPixmap(32, 32)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    col = QColor(color)
    pen = QPen(col, 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    if kind == "studio":
        # 调音台三轨滑块
        for y, kx in ((4.0, 6.0), (8.0, 11.0), (12.0, 7.5)):
            p.drawLine(QPointF(2.5, y), QPointF(13.5, y))
            p.setBrush(col)
            p.drawEllipse(QPointF(kx, y), 1.6, 1.6)
            p.setBrush(Qt.NoBrush)
    elif kind == "route":
        p.drawPolyline([QPointF(2, 5), QPointF(14, 5), QPointF(11, 2)])
        p.drawPolyline([QPointF(14, 11), QPointF(2, 11), QPointF(5, 14)])
    elif kind == "fx":
        # 串联信号块
        p.drawRoundedRect(QRectF(2.2, 4.5, 4.4, 7.0), 1.5, 1.5)
        p.drawRoundedRect(QRectF(9.4, 4.5, 4.4, 7.0), 1.5, 1.5)
        p.drawLine(QPointF(6.8, 8.0), QPointF(9.2, 8.0))
    elif kind == "device":
        # 极简麦克风
        p.drawRoundedRect(QRectF(5.8, 2.2, 4.4, 6.8), 2.2, 2.2)
        p.drawArc(QRectF(3.6, 5.4, 8.8, 6.2), 200 * 16, 140 * 16)
        p.drawLine(QPointF(8.0, 11.8), QPointF(8.0, 13.8))
        p.drawLine(QPointF(5.6, 13.8), QPointF(10.4, 13.8))
    elif kind == "perf":
        # 实时脉冲折线
        p.drawPolyline([
            QPointF(2.0, 8.8), QPointF(4.8, 8.8), QPointF(6.5, 3.6),
            QPointF(9.2, 12.2), QPointF(11.0, 7.6), QPointF(14.0, 7.6),
        ])
    else:
        # 极简齿轮
        p.drawEllipse(QPointF(8.0, 8.0), 2.4, 2.4)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            p.drawLine(
                QPointF(8.0 + math.cos(rad) * 4.2, 8.0 + math.sin(rad) * 4.2),
                QPointF(8.0 + math.cos(rad) * 5.8, 8.0 + math.sin(rad) * 5.8),
            )
    p.end()
    return QIcon(pm)


def make_spinner_icon(angle_deg, color):
    """引擎加载时的矢量圆弧旋转图标（2x 像素密度，随主题着色）。"""
    pm = QPixmap(28, 28)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    c_bg = QColor(color)
    c_bg.setAlpha(65)
    p.setPen(QPen(c_bg, 1.8, Qt.SolidLine, Qt.RoundCap))
    p.drawEllipse(QRectF(2.5, 2.5, 9.0, 9.0))
    p.setPen(QPen(QColor(color), 1.8, Qt.SolidLine, Qt.RoundCap))
    p.drawArc(QRectF(2.5, 2.5, 9.0, 9.0), int(-angle_deg * 16), -110 * 16)
    p.end()
    return QIcon(pm)


class ThemeToggleButton(QPushButton):
    """矢量自绘昼夜切换按钮：以精确双圆弧弯月 / 极简太阳替代系统难看的 Unicode 字符。"""

    def __init__(self, dark=False, parent=None):
        super().__init__("", parent)
        self._dark = bool(dark)
        self._hover = False
        self.setObjectName("winCtrl")
        self.setCursor(Qt.PointingHandCursor)

    def set_dark(self, dark):
        self._dark = bool(dark)
        self.update()

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        side = min(self.width(), self.height()) * 0.62
        side = max(13.0, min(15.5, side))
        scale = side / 24.0
        ox = (self.width() - side) / 2.0
        oy = (self.height() - side) / 2.0
        p.translate(ox, oy)
        p.scale(scale, scale)

        if self._dark:
            col = QColor("#F2CA7E") if self._hover else QColor(T["SECOND"])
            pen = QPen(col, 2.05, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            p.setPen(pen)
            fill = QColor(col)
            fill.setAlpha(36 if self._hover else 22)
            p.setBrush(fill)
            p.drawEllipse(QPointF(12.0, 12.0), 4.1, 4.1)
            for i in range(8):
                ang = math.radians(i * 45.0)
                ca, sa = math.cos(ang), math.sin(ang)
                p.drawLine(
                    QPointF(12.0 + ca * 7.2, 12.0 + sa * 7.2),
                    QPointF(12.0 + ca * 9.3, 12.0 + sa * 9.3),
                )
        else:
            col = QColor(T["INK"]) if self._hover else QColor(T["SECOND"])
            cx1, cy1, r1 = 11.7, 12.3, 8.2
            cx2, cy2, r2 = 15.6, 8.4, 6.9
            dx, dy = cx2 - cx1, cy2 - cy1
            d = math.hypot(dx, dy)
            base1 = math.degrees(math.atan2(-dy, dx))
            a1 = math.degrees(math.acos((r1 * r1 + d * d - r2 * r2) / (2.0 * r1 * d)))
            a2 = math.degrees(math.acos((r2 * r2 + d * d - r1 * r1) / (2.0 * r2 * d)))
            base2 = base1 + 180.0
            path = QPainterPath()
            r1_rect = QRectF(cx1 - r1, cy1 - r1, 2.0 * r1, 2.0 * r1)
            r2_rect = QRectF(cx2 - r2, cy2 - r2, 2.0 * r2, 2.0 * r2)
            path.arcMoveTo(r1_rect, base1 + a1)
            path.arcTo(r1_rect, base1 + a1, 360.0 - 2.0 * a1)
            path.arcTo(r2_rect, base2 + a2, -2.0 * a2)
            path.closeSubpath()
            fill = QColor(col)
            fill.setAlpha(42 if self._hover else 26)
            p.setBrush(fill)
            p.setPen(QPen(col, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
        p.end()


class MiniModeButton(QPushButton):
    """矢量自绘画中画 / Mini 置顶小条按钮，放在标题栏最小化与关闭按键旁，一键切换小条。"""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self._hover = False
        self.setObjectName("winCtrl")
        self.setCursor(Qt.PointingHandCursor)

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        side = min(self.width(), self.height()) * 0.64
        side = max(13.5, min(15.5, side))
        scale = side / 24.0
        ox = (self.width() - side) / 2.0
        oy = (self.height() - side) / 2.0
        p.translate(ox, oy)
        p.scale(scale, scale)

        col = QColor(T["INK"]) if self._hover else QColor(T["SECOND"])
        pen = QPen(col, 1.95, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(2.8, 4.3, 18.4, 15.4), 2.8, 2.8)
        pill = QColor(col)
        pill.setAlpha(245 if self._hover else 205)
        p.setPen(Qt.NoPen)
        p.setBrush(pill)
        p.drawRoundedRect(QRectF(11.3, 11.7, 7.2, 5.2), 1.5, 1.5)
        p.end()


class ThemeTransitionOverlay(QWidget):
    """丝滑羽化径向波纹主题切换遮罩：从切换按钮中心柔和漫开，不遮挡真实圆角与鼠标交互。"""

    def __init__(self, target, old_pm, origin, to_dark=True, corner_radius=16.0, duration=460):
        super().__init__(target)
        self.setObjectName("themeOverlay")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setGeometry(target.rect())
        self._dpr = max(1.0, float(old_pm.devicePixelRatio()))
        self._old_img = old_pm.toImage().convertToFormat(QImage.Format_ARGB32_Premultiplied)
        self._old_img.setDevicePixelRatio(self._dpr)
        self._origin = QPointF(origin)
        self._to_dark = bool(to_dark)
        self._corner = float(corner_radius)
        self._feather = min(96.0, max(44.0, min(self.width(), self.height()) * 0.14))
        w, h = float(self.width()), float(self.height())
        cx, cy = self._origin.x(), self._origin.y()
        self._max_r = max(
            math.hypot(cx, cy), math.hypot(w - cx, cy),
            math.hypot(cx, h - cy), math.hypot(w - cx, h - cy),
        )
        self._progress = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setDuration(int(duration))
        self._anim.setEasingCurve(QEasingCurve.InOutCubic)
        self._anim.valueChanged.connect(self._on_tick)
        self._anim.finished.connect(self._cleanup)

    def start(self):
        self.raise_()
        self.show()
        self._anim.start()

    def set_progress_manual(self, value):
        self._progress = max(0.0, min(1.0, float(value)))
        self.update()

    def _on_tick(self, value):
        self._progress = float(value)
        self.update()

    def _cleanup(self):
        self.hide()
        self.deleteLater()

    def abort(self):
        self._anim.stop()
        self._cleanup()

    def paintEvent(self, _event):
        if self._progress >= 0.999:
            return
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        outer_r = self._progress * (self._max_r + self._feather)
        inner_r = max(0.0, outer_r - self._feather)

        buf = getattr(self, "_scratch_img", None)
        if buf is None or buf.size() != self._old_img.size() or buf.format() != self._old_img.format():
            buf = self._old_img.copy()
            buf.setDevicePixelRatio(self._dpr)
            self._scratch_img = buf
        else:
            cp = QPainter(buf)
            cp.setCompositionMode(QPainter.CompositionMode_Source)
            cp.drawImage(0, 0, self._old_img)
            cp.end()
        if outer_r > 0.5:
            bp = QPainter(buf)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setCompositionMode(QPainter.CompositionMode_DestinationOut)
            grad = QRadialGradient(self._origin, outer_r)
            in_stop = min(0.995, inner_r / outer_r)
            span = max(1e-4, 1.0 - in_stop)
            grad.setColorAt(0.0, QColor(0, 0, 0, 255))
            if in_stop > 0.001:
                grad.setColorAt(in_stop, QColor(0, 0, 0, 255))
            grad.setColorAt(min(0.998, in_stop + span * 0.34), QColor(0, 0, 0, 178))
            grad.setColorAt(min(0.999, in_stop + span * 0.68), QColor(0, 0, 0, 56))
            grad.setColorAt(1.0, QColor(0, 0, 0, 0))
            bp.fillRect(0, 0, w, h, grad)
            bp.end()

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), self._corner, self._corner)
        p.setClipPath(clip)
        p.drawImage(0, 0, buf)

        # 极克制的波前微光晕（切暗如薄暮，切亮如晨光），中段轻现、首尾自然消散
        sheen = math.sin(math.pi * self._progress)
        if outer_r > 6.0 and sheen > 0.02:
            ring_r = outer_r * 0.96
            rg = QRadialGradient(self._origin, max(1.0, ring_r))
            edge = max(0.0, 1.0 - (self._feather * 0.85) / max(1.0, ring_r))
            mid = min(0.99, edge + (1.0 - edge) * 0.52)
            rgb = (160, 174, 196) if self._to_dark else (255, 249, 232)
            peak_a = int(round((22 if self._to_dark else 34) * sheen))
            rg.setColorAt(0.0, QColor(rgb[0], rgb[1], rgb[2], 0))
            if edge > 0.001:
                rg.setColorAt(edge, QColor(rgb[0], rgb[1], rgb[2], 0))
            rg.setColorAt(mid, QColor(rgb[0], rgb[1], rgb[2], peak_a))
            rg.setColorAt(1.0, QColor(rgb[0], rgb[1], rgb[2], 0))
            p.fillRect(0, 0, w, h, rg)
        p.end()


def make_app_icon():
    """优先加载用户自定义 rvc_studio_icon.png，其次加载内置 rvc_studio.ico，否则绘制暖墨圆角声波图标。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (
        os.path.join(here, "rvc_studio_icon.png"),
        os.path.join(RVC_DIR, "rvc_studio_icon.png"),
        os.path.join(here, "rvc_studio.ico"),
        os.path.join(RVC_DIR, "rvc_studio.ico"),
    ):
        if os.path.isfile(candidate):
            ico = QIcon(candidate)
            if not ico.isNull():
                return ico
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128):
        pm = QPixmap(sz, sz)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        r = sz * 0.24
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK))
        p.drawRoundedRect(QRectF(0.5, 0.5, sz - 1.0, sz - 1.0), r, r)
        # 5 根简洁声波竖条（中间主条用翠绿点睛）
        bars = [(0.24, 0.28, WHITE), (0.37, 0.50, WHITE), (0.50, 0.66, "#4ADE80"),
                (0.63, 0.44, WHITE), (0.76, 0.26, WHITE)]
        bw = max(1.6, sz * 0.085)
        for cx, bh_ratio, col in bars:
            bh = sz * bh_ratio
            bx = sz * cx - bw / 2.0
            by = (sz - bh) / 2.0
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(bx, by, bw, bh), bw / 2.0, bw / 2.0)
        p.end()
        icon.addPixmap(pm)
    return icon


def card(title, hint=None):
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(18, 15, 18, 16)
    lay.setSpacing(12)
    head = QHBoxLayout()
    head.setSpacing(8)
    lab = QLabel(title)
    lab.setObjectName("cardTitle")
    head.addWidget(lab)
    head.addStretch(1)
    if hint:
        h = QLabel(hint)
        h.setObjectName("sectionHint")
        head.addWidget(h)
    lay.addLayout(head)
    frame._head_layout = head
    return frame, lay


def make_seg_bar(buttons):
    wrap = QFrame()
    wrap.setObjectName("segWrap")
    lay = QHBoxLayout(wrap)
    lay.setContentsMargins(3, 3, 3, 3)
    lay.setSpacing(2)
    for b in buttons:
        b.setObjectName("segBtn")
        b.setCheckable(True)
        b.setCursor(Qt.PointingHandCursor)
        lay.addWidget(b)
    return wrap


class LevelMeterBar(QWidget):
    """纤细圆角实时电平条（支持 dB 映射与平滑回落）。"""

    def __init__(self, color_key="GREEN", height=6):
        super().__init__()
        self.color_key = color_key
        self.level = 0.0
        self.setFixedHeight(height)

    def set_rms(self, rms):
        prev = self.level
        db = 20.0 * math.log10(max(float(rms), 1e-6))
        norm = max(0.0, min(1.0, (db + 55.0) / 48.0))
        nxt = norm if norm > prev else prev * 0.72 + norm * 0.28
        if nxt < 0.005:
            nxt = 0.0
        self.level = nxt
        if abs(nxt - prev) > 0.004 or (nxt == 0.0 and prev > 0.0):
            self.update()

    def clear(self):
        self.level = 0.0
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        r = h / 2.0
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T["TRACK"]))
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)
        if self.level > 0.01:
            fw = max(h, w * self.level)
            col = QColor("#EF4444") if self.level > 0.92 else QColor(T.get(self.color_key, T["GREEN"]))
            p.setBrush(col)
            p.drawRoundedRect(QRectF(0, 0, fw, h), r, r)


class SmoothWavePill(QWidget):
    """暖纸/炭黑自适应胶囊输出波形：变声正在出声时平滑起伏并亮起，归平即可安心松麦。"""

    def __init__(self, height=38):
        super().__init__()
        self.env = 0.0
        self.phase = 0.0
        self.active = False
        self._idle_drawn = False
        self.placeholder = ""
        self._live = False
        self.setFixedHeight(height)

    def feed_rms(self, rms, running=True):
        if running:
            self._live = True
        if not running:
            if self.env == 0.0 and not self.active and self._idle_drawn:
                return
            self.env = 0.0
            self.active = False
            self._idle_drawn = True
            self.update()
            return
        db = 20.0 * math.log10(max(float(rms), 1e-6))
        target = max(0.0, min(1.0, (db + 48.0) / 36.0))
        nxt = target if target > self.env else self.env * 0.68 + target * 0.32
        if nxt < 0.004:
            nxt = 0.0
        prev_active = self.active
        self.env = nxt
        self.active = nxt > 0.08
        if not self.active and nxt == 0.0:
            if not prev_active and self._idle_drawn:
                return
            self._idle_drawn = True
            self.update()
            return
        self._idle_drawn = False
        self.phase += 0.34 if self.active else 0.08
        self.update()

    def clear(self):
        self.env = 0.0
        self.active = False
        self._idle_drawn = False
        self._live = False
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if w < 16 or h < 12:
            return
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        bg = QColor(T["WAVE_ACT_BG"]) if self.active else QColor(T["SUBTILE"])
        bd = QColor(T["GREEN_BD"]) if self.active else QColor(T["LINE"])
        p.setBrush(bg)
        p.setPen(QPen(bd, 1.0))
        p.drawRoundedRect(rect, 11.0, 11.0)

        pad_x = 12.0
        span = max(4.0, w - pad_x * 2)
        mid = h / 2.0
        amp = (h * 0.36) * self.env
        col = QColor(T["GREEN"] if self.active else T["WAVE_IDLE"])
        pen = QPen(col, 2.2 if self.active else 1.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setBrush(Qt.NoBrush)
        p.setPen(pen)
        if amp < 0.25:
            if self.placeholder and not self._live:
                p.setPen(QColor(T["HELPER"]))
                f = p.font()
                f.setPixelSize(11)
                p.setFont(f)
                p.drawText(rect, Qt.AlignCenter, self.placeholder)
                return
            p.drawLine(QPointF(pad_x, mid), QPointF(pad_x + span, mid))
            return
        path = QPainterPath()
        steps = max(36, int(span / 2.5))
        pi = math.pi
        ph = self.phase
        ph14 = ph * 1.4
        inv_steps = 1.0 / steps
        for i in range(steps + 1):
            u = i * inv_steps
            x = pad_x + u * span
            window = math.sin(pi * u) ** 1.35
            wave = (
                math.sin(u * pi * 5.0 + ph) * 0.65
                + math.sin(u * pi * 9.0 - ph14) * 0.35
            )
            y = mid + wave * amp * window
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        p.drawPath(path)


def field_row(label, widget, label_w=78):
    row = QHBoxLayout()
    row.setSpacing(12)
    lab = QLabel(label)
    lab.setObjectName("fieldLabel")
    lab.setFixedWidth(label_w)
    row.addWidget(lab)
    row.addWidget(widget, 1)
    return row


class ElidedLabel(QLabel):
    """自动省略超长单行文本而不撑宽父布局（悬停显示完整内容）。"""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._full_text = str(text or "")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def minimumSizeHint(self):
        sh = super().minimumSizeHint()
        return QSize(0, sh.height())

    def setText(self, text):
        self._full_text = str(text or "")
        super().setText(self._full_text)
        self.updateGeometry()
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setFont(self.font())
        p.setPen(self.palette().color(self.foregroundRole()))
        r = self.contentsRect()
        fm = QFontMetrics(self.font())
        elided = fm.elidedText(self._full_text, Qt.ElideRight, max(0, r.width()))
        if elided != self._full_text:
            if self.toolTip() != self._full_text:
                self.setToolTip(self._full_text)
        elif self.toolTip() == self._full_text:
            self.setToolTip("")
        p.drawText(r, int(self.alignment()) | Qt.TextSingleLine, elided)
        p.end()


class WaveformWidget(QWidget):
    """滚动波形：镜像填充 + 自适应增益 + 网格。"""

    def __init__(self, color_key="INK"):
        super().__init__()
        self.color_key = color_key
        self.blocks = []
        self.max_blocks = 8
        self.enabled = False
        self.setMinimumHeight(58)

    def push(self, arr):
        try:
            a = np.asarray(arr, dtype=np.float32).ravel()
        except Exception:
            return
        if a.size == 0:
            return
        self.blocks.append(a.copy())
        if len(self.blocks) > self.max_blocks:
            self.blocks.pop(0)
        self.update()

    def clear(self):
        self.blocks = []
        self.update()

    def paintEvent(self, _event):
        try:
            self._paint()
        except Exception:
            pass

    def _paint(self):
        p = QPainter(self)
        try:
            self._paint_body(p)
        finally:
            if p.isActive():
                p.end()

    def _paint_body(self, p):
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if w < 10 or h < 10:
            return

        clip = QPainterPath()
        clip.addRoundedRect(0, 0, w, h, 9, 9)
        p.setClipPath(clip)
        p.fillRect(0, 0, w, h, QColor(T["CARD"]))

        p.setPen(QPen(QColor(T["WAVE_GRID1"]), 1))
        for i in (1, 3):
            y = int(h * i / 4)
            p.drawLine(0, y, w, y)
        p.setPen(QPen(QColor(T["WAVE_GRID2"]), 1))
        for i in (1, 2, 3):
            x = int(w * i / 4)
            p.drawLine(x, 0, x, h)

        p.setPen(QPen(QColor(T["WAVE_MID"]), 1))
        p.drawLine(0, h // 2, w, h // 2)

        if not self.enabled or not self.blocks:
            self._hint(p, w, h, "波形已关闭 · 性能模式" if not self.enabled else "等待音频…")
            return

        data = np.concatenate(self.blocks)
        if data.size == 0:
            self._hint(p, w, h, "等待音频…")
            return
        peak = float(np.abs(data).max())
        if peak < 1e-5:
            self._hint(p, w, h, "无输入信号")
            return

        gain = min(2000.0, 0.92 / max(peak, 1e-6))
        n = data.size
        cols = max(2, w - 2)
        step = max(1, n // cols)
        n_cols = min(cols, n // step)
        if n_cols < 2:
            return
        mid = h / 2.0
        amp = (h - 14) / 2.0

        # 向量化包络降采样（替代逐像素 Python 循环）
        grid = data[: n_cols * step].reshape(n_cols, step)
        hi_v = np.clip(grid.max(axis=1) * gain, -1.0, 1.0)
        lo_v = np.clip(grid.min(axis=1) * gain, -1.0, 1.0)
        top_ys = (mid - hi_v * amp).tolist()
        bot_ys = (mid - lo_v * amp).tolist()
        top_pts = [QPointF(x + 1, y) for x, y in enumerate(top_ys)]
        bot_pts = [QPointF(x + 1, y) for x, y in enumerate(bot_ys)]

        poly = QPolygonF(top_pts + bot_pts[::-1])
        col = QColor(T.get(self.color_key, T["INK"]))
        fill = QColor(col)
        fill.setAlpha(62)
        p.setPen(Qt.NoPen)
        p.setBrush(fill)
        p.drawPolygon(poly)

        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(col, 1.4))
        p.drawPolyline(top_pts)
        p.drawPolyline(bot_pts)

        p.setPen(QColor(T["HELPER"]))
        p.setFont(QFont("Microsoft YaHei UI", 7))
        if gain > 1.5:
            p.drawText(self.rect().adjusted(8, 0, 0, -3), Qt.AlignLeft | Qt.AlignBottom,
                       "×%d" % int(round(gain)))
        secs = len(self.blocks) * 0.3
        p.drawText(self.rect().adjusted(0, 0, -8, -3), Qt.AlignRight | Qt.AlignBottom,
                   "%.1f s" % secs)

    def _hint(self, p, w, h, text):
        p.setPen(QColor(T["HELPER"]))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        p.drawText(self.rect(), Qt.AlignCenter, text)


class MiniFloatingBar(QWidget):
    """超紧凑暖纸置顶小条：突出实时输出波形与电平，辅助判断按麦/松麦时机。"""

    def __init__(self, studio):
        super().__init__(None, Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.studio = studio
        self._drag_pos = None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedWidth(286)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        box = QFrame()
        box.setObjectName("miniShell")
        self._shell_box = box
        self._theme_overlay = None
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 9, 10, 9)
        lay.setSpacing(7)

        top = QHBoxLayout()
        top.setSpacing(3)
        self.lbl_ptt = QLabel("○ 待机")
        self.lbl_ptt.setObjectName("miniPtt")
        self.lbl_ptt.setFixedWidth(60)
        self.lbl_ptt.setAlignment(Qt.AlignCenter)
        self.lbl_ptt.setCursor(Qt.PointingHandCursor)
        self.lbl_ptt.setToolTip("单击一键静音 / 解除静音 · 右键更多快捷选项")
        self.lbl_ptt.mousePressEvent = self._on_ptt_clicked
        set_widget_prop(self.lbl_ptt, "state", "standby")
        self.btn_route = QPushButton()
        self.btn_route.setObjectName("miniRoute")
        self.btn_route.setFixedSize(46, 22)
        self.btn_route.setIconSize(QSize(13, 13))
        self.btn_route.setCursor(Qt.PointingHandCursor)
        self.btn_route.setFocusPolicy(Qt.NoFocus)
        # 和主窗口、热键及右键菜单共用路由，按钮本身不另存状态。
        self.btn_route.clicked.connect(studio._toggle_raw_voice)
        studio.rb_monitor.toggled.connect(self._sync_route)
        self._sync_route(studio.rb_monitor.isChecked())
        b_dec = QPushButton("−")
        b_dec.setObjectName("miniStep")
        b_dec.setFixedSize(22, 22)
        b_dec.clicked.connect(lambda: studio._step_pitch(-1))
        self.lbl_pitch = QLabel("+0")
        self.lbl_pitch.setObjectName("miniPitch")
        self.lbl_pitch.setFixedWidth(26)
        self.lbl_pitch.setAlignment(Qt.AlignCenter)
        b_inc = QPushButton("+")
        b_inc.setObjectName("miniStep")
        b_inc.setFixedSize(22, 22)
        b_inc.clicked.connect(lambda: studio._step_pitch(1))
        self.btn_toggle = QPushButton("▶")
        self.btn_toggle.setObjectName("primary")
        self.btn_toggle.setFixedSize(26, 22)
        self.btn_toggle.setStyleSheet("padding: 0; font-size: 10px; border-radius: 7px;")
        self.btn_toggle.setToolTip("开始 / 停止变声")
        self.btn_toggle.clicked.connect(studio._toggle_running)
        self.btn_expand = QPushButton("↗")
        self.btn_expand.setObjectName("ghost")
        self.btn_expand.setFixedSize(26, 22)
        self.btn_expand.setStyleSheet("padding: 0; font-size: 12px; border-radius: 7px;")
        self.btn_expand.setToolTip("展开完整窗口")
        self.btn_expand.setCursor(Qt.PointingHandCursor)
        self.btn_expand.clicked.connect(studio._exit_mini_mode)
        top.addWidget(self.lbl_ptt)
        top.addWidget(self.btn_route)
        top.addStretch(1)
        top.addWidget(b_dec)
        top.addWidget(self.lbl_pitch)
        top.addWidget(b_inc)
        top.addSpacing(2)
        top.addWidget(self.btn_toggle)
        top.addWidget(self.btn_expand)
        lay.addLayout(top)

        self.wave_pill = SmoothWavePill(height=34)
        lay.addWidget(self.wave_pill)

        meters = QHBoxLayout()
        meters.setSpacing(8)
        for text, attr, ck in (("进", "bar_in", "MET_IN"), ("出", "bar_out", "GREEN")):
            t = QLabel(text)
            t.setObjectName("miniTiny")
            bar = LevelMeterBar(color_key=ck, height=4)
            setattr(self, attr, bar)
            meters.addWidget(t)
            meters.addWidget(bar, 1)
        lay.addLayout(meters)
        outer.addWidget(box)

    def _sync_route(self, raw):
        current, target = ("原声", "变声") if raw else ("变声", "原声")
        self.btn_route.setText(current)
        self.btn_route.setIcon(make_nav_icon("route", T["AMBER" if raw else "SECOND"]))
        self.btn_route.setToolTip(f"当前为{current}，点击切换到{target}")
        self.btn_route.setAccessibleName(f"当前{current}，切换到{target}")
        set_widget_prop(self.btn_route, "route", "raw" if raw else "vc")

    def _on_ptt_clicked(self, event):
        if event.button() == Qt.LeftButton:
            self.studio._toggle_mute()
            event.accept()
            return
        event.ignore()

    def update_audio(self, in_rms, out_rms, running, muted=False, raw_mode=False):
        self.bar_in.set_rms(in_rms if running else 0.0)
        self.bar_out.set_rms(0.0 if muted else (out_rms if running else 0.0))
        self.wave_pill.feed_rms(0.0 if muted else out_rms, running=running and not muted)
        if muted:
            txt, st = "● 已静音", "muted"
        elif not running:
            txt, st = "○ 待机", "standby"
        else:
            txt, st = ("● 输出中", "active") if self.wave_pill.active else ("○ 可松麦", "idle")
            if raw_mode:
                st = "raw"
        if self.lbl_ptt.text() != txt:
            self.lbl_ptt.setText(txt)
        set_widget_prop(self.lbl_ptt, "state", st)

    def sync_meta(self, model_name, pitch, running, delay_ms=0):
        p_txt = "%+d" % int(pitch)
        if self.lbl_pitch.text() != p_txt:
            self.lbl_pitch.setText(p_txt)
        b_txt = "■" if running else "▶"
        if self.btn_toggle.text() != b_txt:
            self.btn_toggle.setText(b_txt)
        want_name = "primaryRunning" if running else "primary"
        if self.btn_toggle.objectName() != want_name:
            self.btn_toggle.setObjectName(want_name)
            self.btn_toggle.style().unpolish(self.btn_toggle)
            self.btn_toggle.style().polish(self.btn_toggle)
        tip = "%s · 延迟 %d ms · 右键切模型/调透明" % (model_name or "RVC Studio", int(delay_ms))
        if self.toolTip() != tip:
            self.setToolTip(tip)

    def set_bar_opacity(self, opacity):
        val = max(0.55, min(1.0, float(opacity)))
        self.setWindowOpacity(val)

    def _snap_to_screen(self):
        self.adjustSize()
        x, y = self.x(), self.y()
        w = max(self.width(), self.sizeHint().width())
        h = self.height() if self.isVisible() else self.sizeHint().height()
        screen = QApplication.screenAt(QPoint(x + w // 2, y + h // 2)) or self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        margin, snap = 4, 18
        if abs(x - geo.left()) <= snap:
            x = geo.left() + margin
        elif abs((x + w) - geo.right()) <= snap:
            x = geo.right() - w - margin
        if abs(y - geo.top()) <= snap:
            y = geo.top() + margin
        elif abs((y + h) - geo.bottom()) <= snap:
            y = geo.bottom() - h - margin
        x = max(geo.left() - 20, min(geo.right() - w + 20, x))
        y = max(geo.top(), min(geo.bottom() - h + 10, y))
        self.move(x, y)

    def contextMenuEvent(self, event):
        menu = _style_popup_menu(QMenu(self))
        act_mute = menu.addAction("●  解除静音" if self.studio.muted else "⊘  一键静音")
        act_mute.triggered.connect(self.studio._toggle_mute)
        is_raw = self.studio.rb_monitor.isChecked()
        act_raw = menu.addAction("●  切回变声" if is_raw else "○  原声直通")
        act_raw.triggered.connect(self.studio._toggle_raw_voice)
        pinned = [m for m in self.studio.pinned_models if m in self.studio._all_models]
        if pinned:
            menu.addSeparator()
            sub = _style_popup_menu(menu.addMenu("★  常用模型"))
            cur_m = self.studio.pth_combo.currentText()
            for m in pinned:
                a = sub.addAction(self.studio._model_display_name(m))
                a.setCheckable(True)
                a.setChecked(m == cur_m)
                a.triggered.connect(lambda _c=False, name=m: self.studio.pth_combo.setCurrentText(name))
        menu.addSeparator()
        op_menu = _style_popup_menu(menu.addMenu("◐  窗口透明"))
        cur_op = int(round(self.windowOpacity() * 100))
        for pct in (100, 90, 78, 65):
            a = op_menu.addAction("%d%%" % pct)
            a.setCheckable(True)
            a.setChecked(abs(cur_op - pct) <= 4)
            a.triggered.connect(lambda _c=False, p=pct: self.studio._set_mini_opacity(p / 100.0))
        menu.addSeparator()
        act_exp = menu.addAction("↗  展开主窗口")
        act_exp.triggered.connect(self.studio._exit_mini_mode)
        menu.exec(event.globalPos())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag_pos is not None:
            self._drag_pos = None
            self._snap_to_screen()
            self.studio._remember_mini_pos(self.x(), self.y())
        super().mouseReleaseEvent(event)


def _style_popup_menu(menu):
    """消除 Windows 原生 QMenu 圆角黑边伪影，保持与暖纸/炭黑卡片一致的干净倒角。"""
    menu.setWindowFlags(
        menu.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
    )
    menu.setAttribute(Qt.WA_TranslucentBackground, True)
    return menu


class TrayPopover(QWidget):
    """同款暖纸/炭黑圆角悬浮托盘面板：无原生菜单黑角与花哨 emoji，卡片化一键直达。"""

    def __init__(self, studio, app_icon):
        super().__init__(
            None,
            Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint,
        )
        self.studio = studio
        self._app_icon = app_icon
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setObjectName("winRoot")
        self.setFixedWidth(252)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(0)

        shell = QFrame()
        shell.setObjectName("trayShell")
        shadow = QGraphicsDropShadowEffect(shell)
        shadow.setBlurRadius(20)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 110))
        shell.setGraphicsEffect(shadow)
        self._shell_box = shell
        self._shadow = shadow
        self._theme_overlay = None
        self._btn_theme = None
        self._body = QVBoxLayout(shell)
        self._body.setContentsMargins(12, 12, 12, 10)
        self._body.setSpacing(8)
        outer.addWidget(shell)

        self._fade = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade.setDuration(130)
        self._fade.setEasingCurve(QEasingCurve.OutCubic)

    def hideEvent(self, event):
        if self._theme_overlay is not None:
            self._theme_overlay.abort()
            self._theme_overlay = None
        super().hideEvent(event)

    def refresh_theme(self):
        dark = self.studio.theme == "dark"
        self._shadow.setColor(
            QColor(0, 0, 0, 130) if dark else QColor(24, 24, 27, 44)
        )
        if self._btn_theme is not None:
            self._btn_theme.set_dark(dark)
            self._btn_theme.setToolTip("切换到暖纸浅色" if dark else "切换到炭黑夜间")
        for w in self.findChildren(QWidget):
            _safe_update_widget(w)
        _safe_update_widget(self)

    def _clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            sub = item.layout()
            if sub is not None:
                self._clear_layout(sub)
                sub.deleteLater()

    def _clear_body(self):
        self._clear_layout(self._body)

    def _add_divider(self):
        d = QFrame()
        d.setObjectName("divider")
        d.setFixedHeight(1)
        self._body.addWidget(d)

    def _run_and_hide(self, fn):
        self.hide()
        fn()

    def rebuild(self):
        self._clear_body()
        st = self.studio
        self._shadow.setColor(
            QColor(0, 0, 0, 130) if st.theme == "dark" else QColor(24, 24, 27, 44)
        )

        # 1) 顶部品牌 + 实时状态 + 一键昼夜切换
        head = QHBoxLayout()
        head.setSpacing(9)
        ico = QLabel()
        ico.setPixmap(self._app_icon.pixmap(26, 26))
        ico.setFixedSize(26, 26)
        meta = QVBoxLayout()
        meta.setSpacing(1)
        title = QLabel("RVC Studio")
        title.setObjectName("trayTitle")
        sub = QLabel()
        sub.setObjectName("traySub")
        cur_disp = st._model_display_name(st.pth_combo.currentText())
        short_disp = cur_disp if len(cur_disp) <= 13 else (cur_disp[:12] + "…")
        if st.muted:
            sub.setText("● 已静音")
            set_widget_prop(sub, "state", "muted")
        elif st.running and st.rb_monitor.isChecked():
            sub.setText("● 原声直通")
            set_widget_prop(sub, "state", "raw")
        elif st.running:
            sub.setText("● 运行中 · %s" % short_disp)
            set_widget_prop(sub, "state", "active")
        else:
            sub.setText("○ 待机 · %s" % short_disp)
            set_widget_prop(sub, "state", "idle")
        meta.addWidget(title)
        meta.addWidget(sub)
        btn_th = ThemeToggleButton(dark=(st.theme == "dark"))
        btn_th.setFixedSize(28, 26)
        btn_th.setToolTip("切换到暖纸浅色" if st.theme == "dark" else "切换到炭黑夜间")
        btn_th.clicked.connect(st._toggle_theme)
        self._btn_theme = btn_th
        head.addWidget(ico)
        head.addLayout(meta, 1)
        head.addWidget(btn_th)
        self._body.addLayout(head)

        # 2) 主启停按钮 + 静音/原声双快捷胶囊
        btn_run = QPushButton("■  停止变声" if st.running else "▶  开始变声")
        btn_run.setObjectName("primaryRunning" if st.running else "primary")
        btn_run.setStyleSheet("padding: 7px 12px; border-radius: 9px; font-size: 12px;")
        btn_run.setEnabled(st.engine is not None)
        btn_run.setCursor(Qt.PointingHandCursor)
        btn_run.clicked.connect(lambda: self._run_and_hide(st._toggle_running))
        self._body.addWidget(btn_run)

        qrow = QHBoxLayout()
        qrow.setSpacing(6)
        b_mute = QPushButton("● 已静音" if st.muted else "静音")
        b_mute.setObjectName("trayQuick")
        b_mute.setCursor(Qt.PointingHandCursor)
        set_widget_prop(b_mute, "state", "muted" if st.muted else "idle")
        b_mute.clicked.connect(lambda: (st._toggle_mute(), self.rebuild()))
        is_raw = st.rb_monitor.isChecked()
        b_raw = QPushButton("● 原声中" if is_raw else "原声直通")
        b_raw.setObjectName("trayQuick")
        b_raw.setCursor(Qt.PointingHandCursor)
        set_widget_prop(b_raw, "state", "raw" if is_raw else "idle")
        b_raw.clicked.connect(lambda: (st._toggle_raw_voice(), self.rebuild()))
        qrow.addWidget(b_mute, 1)
        qrow.addWidget(b_raw, 1)
        self._body.addLayout(qrow)

        # 3) 常用置顶模型一键直切（不用二级悬浮菜单）
        pinned = [m for m in st.pinned_models if m in st._all_models][:5]
        if pinned:
            self._add_divider()
            sec = QLabel("常用模型")
            sec.setObjectName("traySection")
            self._body.addWidget(sec)
            cur_m = st.pth_combo.currentText()
            mlay = QVBoxLayout()
            mlay.setSpacing(2)
            for m in pinned:
                bm = QPushButton("★  %s" % st._model_display_name(m))
                bm.setObjectName("trayItem")
                bm.setCursor(Qt.PointingHandCursor)
                set_widget_prop(bm, "active", "true" if m == cur_m else "false")
                bm.clicked.connect(
                    lambda _c=False, name=m: self._run_and_hide(
                        lambda: st.pth_combo.setCurrentText(name)
                    )
                )
                mlay.addWidget(bm)
            self._body.addLayout(mlay)

        # 4) 窗口操作 + 彻底退出（统一对齐无 emoji）
        self._add_divider()
        actions = QVBoxLayout()
        actions.setSpacing(2)
        if not st.mini_bar.isVisible():
            b_mini = QPushButton("↙  Mini 置顶小条")
            b_mini.setObjectName("trayItem")
            b_mini.setCursor(Qt.PointingHandCursor)
            b_mini.clicked.connect(lambda: self._run_and_hide(st._enter_mini_mode))
            actions.addWidget(b_mini)
        b_main = QPushButton("↗  打开主窗口")
        b_main.setObjectName("trayItem")
        b_main.setCursor(Qt.PointingHandCursor)
        b_main.clicked.connect(lambda: self._run_and_hide(st._exit_mini_mode))
        actions.addWidget(b_main)
        self._body.addLayout(actions)

        self._add_divider()
        b_quit = QPushButton("×  彻底退出")
        b_quit.setObjectName("trayDanger")
        b_quit.setCursor(Qt.PointingHandCursor)
        b_quit.clicked.connect(lambda: self._run_and_hide(st._quit_app))
        self._body.addWidget(b_quit)
        if self.isVisible():
            for child in self._shell_box.children():
                if isinstance(child, QWidget) and child is not self._theme_overlay:
                    child.show()
        self._body.activate()
        self.adjustSize()

    def popup_at(self, pos):
        self.rebuild()
        screen = QApplication.screenAt(pos) or QApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else QRectF(0, 0, 1920, 1080).toRect()
        w, h = self.sizeHint().width(), self.sizeHint().height()
        x = pos.x() - w // 2
        y = pos.y() - h - 8
        if y < geo.top() + 8:
            y = pos.y() + 8
        x = max(geo.left() + 8, min(geo.right() - w - 8, x))
        y = max(geo.top() + 8, min(geo.bottom() - h - 8, y))
        self.move(int(x), int(y))
        self._fade.stop()
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()
        self.activateWindow()
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.start()


class CloseConfirmDialog(QDialog):
    """首次点击关闭按钮时弹出的圆角卡片确认框：支持选最小化托盘/直接退出并记忆选择。"""

    def __init__(self, parent, running=False, dark=False):
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setModal(True)
        self.setObjectName("winRoot")
        self.setFixedWidth(382)
        self._drag_pos = None
        self._choice = "tray"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        shell = QFrame()
        shell.setObjectName("trayShell")
        shadow = QGraphicsDropShadowEffect(shell)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 5)
        shadow.setColor(QColor(0, 0, 0, 135) if dark else QColor(24, 24, 27, 46))
        shell.setGraphicsEffect(shadow)
        lay = QVBoxLayout(shell)
        lay.setContentsMargins(18, 15, 18, 16)
        lay.setSpacing(12)
        outer.addWidget(shell)

        head = QHBoxLayout()
        title = QLabel("关闭 RVC Studio")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        b_cls = QPushButton("×")
        b_cls.setObjectName("winClose")
        b_cls.setFixedSize(26, 24)
        b_cls.setCursor(Qt.PointingHandCursor)
        b_cls.clicked.connect(self.reject)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(b_cls)
        lay.addLayout(head)

        sub = QLabel(
            "当前正在变声中，请选择关闭主窗口时的操作："
            if running else "请选择点击关闭按钮时的操作："
        )
        sub.setObjectName("sectionHint")
        lay.addWidget(sub)

        self._opts = {}
        self._radios = {}
        grp = QButtonGroup(self)
        for key, label, desc in (
            ("tray", "最小化到系统托盘", "隐藏到右下角托盘（可能在任务栏「^」内，再次启动可直接唤出）"),
            ("quit", "直接退出程序", "停止音频引擎并彻底退出 RVC Studio"),
        ):
            box = QFrame()
            box.setObjectName("closeOpt")
            box.setCursor(Qt.PointingHandCursor)
            bl = QVBoxLayout(box)
            bl.setContentsMargins(12, 9, 12, 9)
            bl.setSpacing(2)
            rb = QRadioButton(label)
            rb.setStyleSheet("font-size: 12.5px; font-weight: 600;")
            rb.setCursor(Qt.PointingHandCursor)
            grp.addButton(rb)
            dl = QLabel(desc)
            dl.setObjectName("hint")
            dl.setContentsMargins(22, 0, 0, 0)
            bl.addWidget(rb)
            bl.addWidget(dl)
            box.mousePressEvent = lambda _e, b=rb: b.setChecked(True)
            rb.toggled.connect(lambda checked, k=key: checked and self._select(k))
            self._opts[key] = box
            self._radios[key] = rb
            lay.addWidget(box)

        self.chk_remember = QCheckBox("记住我的选择（后续可在设置 / 音频设备中修改）")
        self.chk_remember.setChecked(False)
        lay.addWidget(self.chk_remember)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        btns.addStretch(1)
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("ghost")
        b_cancel.setCursor(Qt.PointingHandCursor)
        b_cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton("最小化到托盘")
        self.btn_ok.setObjectName("primary")
        self.btn_ok.setStyleSheet("padding: 7px 16px; border-radius: 9px; font-size: 12px;")
        self.btn_ok.setCursor(Qt.PointingHandCursor)
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self.accept)
        btns.addWidget(b_cancel)
        btns.addWidget(self.btn_ok)
        lay.addLayout(btns)

        self._radios["tray"].setChecked(True)
        self._select("tray")
        self.adjustSize()

    def _select(self, key):
        self._choice = key
        for k, box in self._opts.items():
            set_widget_prop(box, "selected", "true" if k == key else "false")
        is_quit = key == "quit"
        self.btn_ok.setText("确认退出" if is_quit else "最小化到托盘")
        self.btn_ok.setObjectName("primaryRunning" if is_quit else "primary")
        self.btn_ok.style().unpolish(self.btn_ok)
        self.btn_ok.style().polish(self.btn_ok)

    def choice(self):
        return self._choice

    def remember(self):
        return self.chk_remember.isChecked()

    def showEvent(self, event):
        super().showEvent(event)
        par = self.parentWidget()
        if par is not None and par.isVisible():
            g = par.frameGeometry()
            self.move(
                g.center().x() - self.width() // 2,
                g.center().y() - self.height() // 2,
            )

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() <= 48:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        super().mouseReleaseEvent(event)


_SKIP_SCAN_DIRS = frozenset({
    "uvr5_weights", "pretrained", "pretrained_v2", "site-packages", "__pycache__", ".git",
})
_RAW_TRAIN_CKPT_RE = re.compile(r"^[gd]_\d+\.pth$", re.IGNORECASE)


def _is_scannable_pth(path):
    """过滤非 RVC 权重（如 site-packages/*.pth、训练原始 G_/D_、UVR5/预训练目录）。"""
    if not path or not os.path.isfile(path):
        return False
    base = os.path.basename(path)
    if not base.lower().endswith(".pth") or _RAW_TRAIN_CKPT_RE.match(base):
        return False
    parts = {p.lower() for p in os.path.normpath(os.path.dirname(path)).split(os.sep)}
    if parts & _SKIP_SCAN_DIRS:
        return False
    try:
        return os.path.getsize(path) >= 1_000_000
    except OSError:
        return False


def _scan_dir_pth_count(root_dir):
    if not root_dir or not os.path.isdir(root_dir):
        return -1
    cnt = 0
    for dp, dn, fn in os.walk(root_dir):
        dn[:] = [d for d in dn if d.lower() not in _SKIP_SCAN_DIRS]
        for f in fn:
            if f.lower().endswith(".pth") and not re.search(r"_e\d+_s\d+\.pth$", f):
                if _is_scannable_pth(os.path.join(dp, f)):
                    cnt += 1
    return cnt


class ModelDirsDialog(QDialog):
    """管理额外模型目录：支持多文件夹递归扫描，子文件夹自动作为左侧分类分组。"""

    def __init__(self, parent, extra_dirs, dark=False):
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setModal(True)
        self.setObjectName("winRoot")
        self.setFixedWidth(490)
        self._drag_pos = None
        self._dirs = [os.path.normpath(d) for d in (extra_dirs or []) if str(d or "").strip()]

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        shell = QFrame()
        shell.setObjectName("trayShell")
        shadow = QGraphicsDropShadowEffect(shell)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 5)
        shadow.setColor(QColor(0, 0, 0, 135) if dark else QColor(24, 24, 27, 46))
        shell.setGraphicsEffect(shadow)
        lay = QVBoxLayout(shell)
        lay.setContentsMargins(18, 15, 18, 16)
        lay.setSpacing(10)
        outer.addWidget(shell)

        head = QHBoxLayout()
        title = QLabel("模型目录管理")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        b_cls = QPushButton("×")
        b_cls.setObjectName("winClose")
        b_cls.setFixedSize(26, 24)
        b_cls.setCursor(Qt.PointingHandCursor)
        b_cls.clicked.connect(self.reject)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(b_cls)
        lay.addLayout(head)

        def_box = QFrame()
        def_box.setObjectName("subTile")
        dl = QHBoxLayout(def_box)
        dl.setContentsMargins(10, 7, 10, 7)
        dl.setSpacing(8)
        lbl_def = QLabel("默认目录：%s" % WEIGHTS_DIR)
        lbl_def.setObjectName("hint")
        lbl_def.setWordWrap(True)
        b_open_def = QPushButton("打开")
        b_open_def.setObjectName("ghost")
        b_open_def.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        b_open_def.clicked.connect(lambda: self._open_path(WEIGHTS_DIR))
        dl.addWidget(lbl_def, 1)
        dl.addWidget(b_open_def)
        lay.addWidget(def_box)

        sub = QLabel("额外模型目录（递归扫描 .pth 与 .index，子文件夹名自动作为分类）")
        sub.setObjectName("sectionHint")
        lay.addWidget(sub)

        self.list_w = QListWidget()
        self.list_w.setObjectName("dirList")
        self.list_w.setMinimumHeight(130)
        self.list_w.setMaximumHeight(220)
        self.list_w.currentRowChanged.connect(lambda _r: self._sync_btns())
        lay.addWidget(self.list_w)

        row_act = QHBoxLayout()
        row_act.setSpacing(7)
        b_add = QPushButton("+ 添加文件夹")
        b_add.setObjectName("ghost")
        b_add.setCursor(Qt.PointingHandCursor)
        b_add.clicked.connect(self._add_dir)
        self.b_rem = QPushButton("移除选中")
        self.b_rem.setObjectName("ghost")
        self.b_rem.setCursor(Qt.PointingHandCursor)
        self.b_rem.clicked.connect(self._remove_dir)
        self.b_open = QPushButton("打开目录")
        self.b_open.setObjectName("ghost")
        self.b_open.setCursor(Qt.PointingHandCursor)
        self.b_open.clicked.connect(self._open_selected)
        b_ok = QPushButton("完成并刷新")
        b_ok.setObjectName("primary")
        b_ok.setStyleSheet("padding: 6px 15px; border-radius: 9px; font-size: 12px;")
        b_ok.setCursor(Qt.PointingHandCursor)
        b_ok.clicked.connect(self.accept)
        row_act.addWidget(b_add)
        row_act.addWidget(self.b_rem)
        row_act.addWidget(self.b_open)
        row_act.addStretch(1)
        row_act.addWidget(b_ok)
        lay.addLayout(row_act)

        self._refresh_list()

    def _refresh_list(self):
        self.list_w.clear()
        for d in self._dirs:
            cnt = _scan_dir_pth_count(d)
            tag = ("%d 个模型" % cnt) if cnt >= 0 else "目录不存在"
            it = QListWidgetItem("%s   ·   %s" % (d, tag))
            it.setData(Qt.UserRole, d)
            it.setToolTip(d)
            self.list_w.addItem(it)
        self._sync_btns()

    def _sync_btns(self):
        has_sel = self.list_w.currentRow() >= 0
        self.b_rem.setEnabled(has_sel)
        self.b_open.setEnabled(has_sel)

    def _add_dir(self):
        start = self._dirs[-1] if self._dirs else os.path.dirname(RVC_DIR)
        chosen = QFileDialog.getExistingDirectory(self, "选择模型文件夹", start)
        if not chosen:
            return
        norm = os.path.normpath(os.path.abspath(chosen))
        w_norm = os.path.normcase(os.path.abspath(WEIGHTS_DIR))
        if os.path.normcase(norm) == w_norm:
            return
        if any(os.path.normcase(os.path.abspath(x)) == os.path.normcase(norm) for x in self._dirs):
            return
        self._dirs.append(norm)
        self._refresh_list()
        self.list_w.setCurrentRow(self.list_w.count() - 1)

    def _remove_dir(self):
        row = self.list_w.currentRow()
        if 0 <= row < len(self._dirs):
            self._dirs.pop(row)
            self._refresh_list()

    def _open_selected(self):
        row = self.list_w.currentRow()
        if 0 <= row < len(self._dirs):
            self._open_path(self._dirs[row])

    @staticmethod
    def _open_path(path):
        if path and os.path.exists(path):
            try:
                os.startfile(path)
            except OSError:
                pass

    def dirs(self):
        return list(self._dirs)

    def showEvent(self, event):
        super().showEvent(event)
        par = self.parentWidget()
        if par is not None and par.isVisible():
            g = par.frameGeometry()
            self.move(g.center().x() - self.width() // 2, g.center().y() - self.height() // 2)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() <= 48:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        super().mouseReleaseEvent(event)


def _parse_win_hotkey(spec):
    """解析 'Alt+M' / 'Ctrl+Shift+F8' 为 Windows (modifiers, vk)，无效返回 None。"""
    text = (spec or "").strip()
    if not text:
        return None
    parts = [p.strip().upper() for p in text.split("+") if p.strip()]
    if not parts:
        return None
    mods = 0x4000  # MOD_NOREPEAT：长按不连发抖动
    key_tok = parts[-1]
    for p in parts[:-1]:
        if p == "ALT":
            mods |= 0x0001
        elif p in ("CTRL", "CONTROL"):
            mods |= 0x0002
        elif p == "SHIFT":
            mods |= 0x0004
        elif p in ("WIN", "META"):
            mods |= 0x0008
    if len(key_tok) == 1 and ("A" <= key_tok <= "Z" or "0" <= key_tok <= "9"):
        return mods, ord(key_tok)
    if key_tok.startswith("F") and key_tok[1:].isdigit():
        fn = int(key_tok[1:])
        if 1 <= fn <= 12:
            return mods, 0x70 + (fn - 1)
    special = {
        "SPACE": 0x20, "TAB": 0x09, "INSERT": 0x2D, "INS": 0x2D,
        "DELETE": 0x2E, "DEL": 0x2E,
        "HOME": 0x24, "END": 0x23,
        "PGUP": 0x21, "PAGEUP": 0x21, "PGDOWN": 0x22, "PAGEDOWN": 0x22,
        "`": 0xC0, "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD,
    }
    if key_tok in special:
        return mods, special[key_tok]
    return None


if sys.platform == "win32":
    import ctypes as _win_ctypes
    from ctypes import wintypes as _win_wintypes
    try:
        _WIN_USER32 = _win_ctypes.windll.user32
    except Exception:
        _WIN_USER32 = None
else:
    _win_ctypes = None
    _win_wintypes = None
    _WIN_USER32 = None


class _WinHotkeyFilter(QAbstractNativeEventFilter):
    """拦截 Win32 WM_HOTKEY（纯 RegisterHotKey，无键盘钩子，不触发反作弊）。"""

    def __init__(self, on_trigger):
        super().__init__()
        self._on_trigger = on_trigger

    def nativeEventFilter(self, event_type, message):
        if _win_wintypes is not None and event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = _win_wintypes.MSG.from_address(int(message))
                if msg.message == 0x0312:  # WM_HOTKEY
                    self._on_trigger(int(msg.wParam))
                    return True, 0
            except Exception:
                pass
        return False, 0


class HotkeyButton(QPushButton):
    """点击录制全局快捷键（Esc 清除绑定），支持常见组合键与 F1–F12。"""
    changed = Signal(str)

    def __init__(self, initial=""):
        super().__init__()
        self.setObjectName("hotkeyBtn")
        self.setCursor(Qt.PointingHandCursor)
        self._recording = False
        self._spec = ""
        self.set_hotkey(initial)
        self.clicked.connect(self._begin_record)

    def hotkey(self):
        return self._spec

    def set_hotkey(self, spec):
        self._spec = (spec or "").strip()
        self._recording = False
        set_widget_prop(self, "recording", "false")
        self.setText(self._spec if self._spec else "未绑定")

    def _begin_record(self):
        self._recording = True
        set_widget_prop(self, "recording", "true")
        self.setText("请按键… (Esc 清除)")
        self.setFocus()

    def focusOutEvent(self, event):
        if self._recording:
            self.set_hotkey(self._spec)
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if not self._recording:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in (Qt.Key_Control, Qt.Key_Shift, Qt.Key_Alt, Qt.Key_Meta):
            return
        if key == Qt.Key_Escape:
            self.set_hotkey("")
            self.changed.emit("")
            return
        mods = event.modifiers()
        tokens = []
        if mods & Qt.ControlModifier:
            tokens.append("Ctrl")
        if mods & Qt.AltModifier:
            tokens.append("Alt")
        if mods & Qt.ShiftModifier:
            tokens.append("Shift")
        kname = QKeySequence(key).toString(QKeySequence.PortableText).upper()
        if not kname:
            return
        spec = "+".join(tokens + [kname])
        if _parse_win_hotkey(spec) is None:
            self.setText("不支持该键")
            return
        self.set_hotkey(spec)
        self.changed.emit(spec)


class EngineLoader(QThread):
    ready = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            if APP_DIR not in sys.path:
                sys.path.insert(0, APP_DIR)
            if RVC_DIR not in sys.path:
                sys.path.insert(0, RVC_DIR)
            import rvc_engine

            engine = rvc_engine.VoiceEngine()
            self.ready.emit(engine)
        except ModuleNotFoundError as exc:
            if getattr(exc, "name", "") == "rvc_engine":
                self.failed.emit(
                    "未找到核心模块 rvc_engine.py（当前程序目录：%s）。\n\n"
                    "请确认已将 RVC Studio 压缩包内全部文件平铺解压到原版 RVC 根目录（与 assets、configs、runtime 同级），不要漏拷文件。"
                    % APP_DIR
                )
            else:
                self.failed.emit("%s: %s" % (type(exc).__name__, exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit("%s: %s" % (type(exc).__name__, exc))


class _IndexRequest:
    """同一路径加载期间只更新占比。工作线程只读普通 Python 状态，不访问控件。"""

    def __init__(self, path, rate):
        self.path = path
        self._rate = rate
        self._lock = threading.Lock()

    def update(self, rate):
        with self._lock:
            if self._rate is None:  # 已取消或已完成
                return False
            self._rate = rate
            return True

    def latest_rate(self):
        with self._lock:
            self._last_read = self._rate
            return self._rate

    def run(self, engine):
        try:
            while True:
                rate = self.latest_rate()
                if rate is None:
                    return True
                ok = engine.hot_switch_index(self.path, rate, latest_rate=self.latest_rate)
                # 最后一次取值到提交结束之间仍可能拖动滑块。复用已加载的索引补上最新值。
                with self._lock:
                    if not ok or self._rate is None or self._last_read == self._rate:
                        self._rate = None
                        return ok
        finally:
            self.update(None)


class HotTaskWorker(QThread):
    done = Signal(bool, str)

    def __init__(self, fn, label="", parent=None):
        super().__init__(parent)
        self._fn = fn
        self._label = label

    def run(self):
        try:
            ok = self._fn()
            self.done.emit(bool(ok) if ok is not None else True, self._label)
        except Exception as exc:  # noqa: BLE001
            self.done.emit(False, "%s：%s" % (self._label, exc))


class EngineWorker(QThread):
    log = Signal(str)
    ready = Signal()
    failed = Signal(str)
    device_failed = Signal(str)

    def __init__(self, engine, values, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.values = values

    def run(self):
        try:
            if not self.engine.set_values(self.values):
                self.failed.emit("参数校验失败")
                return
            self.engine.start_vc()
            self.ready.emit()
        except Exception as exc:  # noqa: BLE001
            from tools.audio_backend import device_error_message
            message = device_error_message(
                exc, self.values.get("sg_hostapi"), self.values.get("sg_input_device"),
                self.values.get("sg_output_device"),
            )
            if message:
                LOGGER.exception("音频设备启动失败")
                self.device_failed.emit(message)
            else:
                self.failed.emit("%s: %s" % (type(exc).__name__, exc))


try:
    from tools import updater as _UPDATER_MOD
    APP_VERSION = getattr(_UPDATER_MOD, "APP_VERSION", "v3.2.7")
except Exception:
    _UPDATER_MOD = None
    APP_VERSION = "v3.2.7"


_ORPHAN_STUDIO_WORKERS = []


class UpdateCheckWorker(QThread):
    loaded = Signal(list)
    failed = Signal(str)

    def __init__(self, mirror_prefix="", parent=None):
        super().__init__(parent)
        self.mirror_prefix = mirror_prefix
        self._cancel_ev = threading.Event()

    def request_cancel(self):
        self._cancel_ev.set()

    def run(self):
        try:
            if _UPDATER_MOD is None:
                raise RuntimeError("未找到 tools/updater.py 更新模块")
            items = _UPDATER_MOD.fetch_releases(mirror_prefix=self.mirror_prefix)
            if not self._cancel_ev.is_set():
                self.loaded.emit(items)
        except Exception as exc:  # noqa: BLE001
            if not self._cancel_ev.is_set():
                self.failed.emit(str(exc))


class UpdateInstallWorker(QThread):
    stage = Signal(str)
    progress = Signal(int, int)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, tag, install_dir, current_version, mirror_prefix="", zip_url=None, parent=None):
        super().__init__(parent)
        self.tag = tag
        self.install_dir = install_dir
        self.current_version = current_version
        self.mirror_prefix = mirror_prefix
        self.zip_url = zip_url
        self._cancel_ev = threading.Event()

    def request_cancel(self):
        self._cancel_ev.set()

    def run(self):
        try:
            if _UPDATER_MOD is None:
                raise RuntimeError("未找到 tools/updater.py 更新模块")
            kwargs = dict(
                current_version=self.current_version,
                mirror_prefix=self.mirror_prefix,
                zip_url=self.zip_url,
                on_progress=lambda d, t: (not self._cancel_ev.is_set()) and self.progress.emit(int(d), int(t)),
                on_stage=lambda s: (not self._cancel_ev.is_set()) and self.stage.emit(str(s)),
            )
            try:
                import inspect
                if "cancel_event" in inspect.signature(_UPDATER_MOD.install_release).parameters:
                    kwargs["cancel_event"] = self._cancel_ev
            except Exception:
                pass
            res = _UPDATER_MOD.install_release(self.tag, self.install_dir, **kwargs)
            if not self._cancel_ev.is_set():
                self.done.emit(res)
        except Exception as exc:  # noqa: BLE001
            if not self._cancel_ev.is_set():
                self.failed.emit(str(exc))


class BackupRestoreWorker(QThread):
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, install_dir, backup_name, current_version, parent=None):
        super().__init__(parent)
        self.install_dir = install_dir
        self.backup_name = backup_name
        self.current_version = current_version

    def run(self):
        try:
            if _UPDATER_MOD is None:
                raise RuntimeError("未找到 tools/updater.py 更新模块")
            res = _UPDATER_MOD.restore_backup(
                self.install_dir, self.backup_name, current_version=self.current_version,
            )
            self.done.emit(res)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class Studio(QMainWindow):
    engine_log = Signal(str)
    engine_error = Signal(str, bool)
    audition_finished = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RVC Studio %s" % APP_VERSION)
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.resize(1004, 694)
        self.setMinimumSize(900, 610)
        self._drag_pos = None
        self.running = False
        self.muted = False
        self._force_quit = False
        self._close_action = "ask"
        self._tray_notified = False
        self._audition_state = "idle"
        self._mini_pos = None
        self._mini_opacity = 0.96
        self._releases = []
        self._upd_worker = None
        self._upd_busy = False
        self._update_mirror = ""
        self._hotkey_specs = {"mute": "Ctrl+Shift+M", "raw": "Ctrl+Shift+V"}
        self._registered_hotkeys = {}
        self._hotkey_filter = None
        self.tray = None
        self.engine = None
        self._infer_device_pref = "auto"
        self._precision_pref = "auto"
        self._cuda_graph_pref = (os.environ.get("RVC_CUDA_GRAPH") != "0")
        self.worker = None
        self._starting = False
        self._hot_worker = None
        self._hot_busy = False
        self._config_diagnostics = ConfigDiagnostics()
        self._hot_pending = None
        self._index_request = None
        self._switching_model_ui = False
        self._live_workers = []
        self._pending_formant = None
        self.sliders = {}
        self.value_edits = {}
        self.model_presets = {}
        self.named_presets = {}
        self._selected_named_preset = ""
        self._preset_undo = None
        self.pinned_models = []
        self.model_aliases = {}
        self.extra_model_dirs = []
        self._model_categories = {}
        self._model_category_filter = ""
        self._dir_pth_counts = {}
        self._calib_cached_audio = None
        self._all_models = []
        self._active_route = None
        self._device_retry_used = False
        self.theme = "light"
        self._current_model = ""
        self._preset_guard = False
        self._last_scope_seq = -1
        self._in_rms_q = []
        self._out_rms_q = []
        self._last_delay_ms = 0
        self.layout_mode = _read_layout_pref()
        self._layout_pref = self.layout_mode
        self._modern = self.layout_mode == "modern"

        class _ShadowRoot(QWidget):
            """在 12 px 外边距上直接绘制柔和多层圆角投影，替代全窗体 QGraphicsDropShadowEffect 消除 60 FPS CPU 模糊卡顿。"""

            def __init__(self, studio_ref):
                super().__init__()
                self._st = studio_ref
                self.setObjectName("winRoot")

            def paintEvent(self, _ev):
                if self._st.isMaximized():
                    return
                p = QPainter(self)
                p.setRenderHint(QPainter.Antialiasing)
                dark = (getattr(self._st, "theme", "light") == "dark")
                base = QColor(0, 0, 0) if dark else QColor(24, 24, 27)
                alphas = (28, 22, 16, 11, 7, 4) if dark else (14, 11, 8, 6, 4, 2)
                r0 = QRectF(12.0, 12.0, self.width() - 24.0, self.height() - 24.0)
                p.setPen(Qt.NoPen)
                for idx, a in enumerate(alphas):
                    pad = float(idx + 1) * 1.8
                    c = QColor(base)
                    c.setAlpha(a)
                    p.setBrush(c)
                    p.drawRoundedRect(
                        r0.adjusted(-pad, -pad * 0.55 + 2.0, pad, pad + 3.0),
                        16.0 + pad * 0.5, 16.0 + pad * 0.5,
                    )
                p.end()

        root = _ShadowRoot(self)
        self._shadow_root = root
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(0)
        self._outer_layout = outer

        shell_frame = QFrame()
        shell_frame.setObjectName("appShell")
        self._shell_frame = shell_frame
        self._theme_overlay = None
        outer.addWidget(shell_frame)

        shell = QHBoxLayout(shell_frame)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        shell.addWidget(self._build_sidebar())

        right_col = QWidget()
        right_col.setObjectName("rightPane")
        rlay = QVBoxLayout(right_col)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setSpacing(0)
        rlay.addWidget(self._build_titlebar())

        self.pages = QStackedWidget()
        self.pages.addWidget(self._page_studio())
        self.pages.addWidget(self._page_fx_rack())
        self.pages.addWidget(self._page_device())
        self.pages.addWidget(self._page_perf())
        if self._modern:
            self.pages.addWidget(self._page_settings())
        rlay.addWidget(self.pages, 1)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 6, 4)
        grip_row.addStretch(1)
        grip = QSizeGrip(self)
        grip.setFixedSize(12, 12)
        grip_row.addWidget(grip)
        rlay.addLayout(grip_row)

        shell.addWidget(right_col, 1)
        self._switch_page(0)

        self.mini_bar = MiniFloatingBar(self)
        app_icon = make_app_icon()
        self.setWindowIcon(app_icon)
        self.mini_bar.setWindowIcon(app_icon)

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._poll_status)
        self.device_timer = QTimer(self)
        self.device_timer.setInterval(2500)
        self.device_timer.timeout.connect(self._check_devices)
        self.wave_timer = QTimer(self)
        self.wave_timer.setInterval(30)
        self.wave_timer.timeout.connect(self._poll_wave)
        self._formant_timer = QTimer(self)
        self._formant_timer.setSingleShot(True)
        self._formant_timer.timeout.connect(self._flush_formant)
        self._hot_model_timer = QTimer(self)
        self._hot_model_timer.setSingleShot(True)
        self._hot_model_timer.timeout.connect(self._run_hot_model_switch)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(450)
        self._save_timer.timeout.connect(self._save_settings)
        self.refresh_devices(scan_models=False)
        self._load_settings()
        self._sync_engine_picker()
        self._sync_mini_meta()
        self._setup_tray(app_icon)
        self._setup_global_hotkeys()

        self.engine_log.connect(self.append_log)
        self.engine_error.connect(self._handle_engine_error)
        self.audition_finished.connect(self._on_audition_finished)
        self.btn_start.setEnabled(False)
        self._load_anim_timer = None
        self._load_anim_deg = 0
        if self._modern:
            self.btn_start.setText(" 引擎加载中…")
            self.btn_start.setIconSize(QSize(14, 14))
            self.btn_start.setIcon(make_spinner_icon(0, T["SECOND"]))
            self._load_anim_timer = QTimer(self)
            self._load_anim_timer.setInterval(90)
            self._load_anim_timer.timeout.connect(self._tick_load_spinner)
            self._load_anim_timer.start()
        self.append_log("正在加载音频引擎…（首次约 5–10 秒）")
        self.engine_loader = EngineLoader(self)
        self.engine_loader.ready.connect(self._on_engine_ready)
        self.engine_loader.failed.connect(self._on_engine_failed)
        self.engine_loader.finished.connect(lambda w=self.engine_loader: self._reap_worker(w))
        self._live_workers.append(self.engine_loader)
        self.engine_loader.start()
        self._refresh_backups()
        QTimer.singleShot(2800, self._maybe_auto_check_update)

    def _reap_worker(self, w):
        """仅在 QThread.finished 后回收后台线程，彻底杜绝 0xC0000409 闪退。"""
        if w is None:
            return
        try:
            w.wait(500)
        except Exception:
            pass
        if self.worker is w:
            self.worker = None
        if self._hot_worker is w:
            self._hot_worker = None
        if self._upd_worker is w:
            self._upd_worker = None
        if getattr(self, "engine_loader", None) is w:
            self.engine_loader = None
        if w in self._live_workers:
            self._live_workers.remove(w)
        try:
            w.deleteLater()
        except Exception:
            pass

    def _on_engine_ready(self, engine):
        self.engine = engine
        engine.singing_c_enabled = self.chk_singing_c.isChecked()
        engine.on_log(self.engine_log.emit)
        engine.on_error(self._on_engine_error)
        engine.set_muted(self.muted)
        if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None and hasattr(engine, "set_fx_rack_state"):
            engine.set_fx_rack_state(self.fx_rack_page.get_state())
        self._fill_infer_devices()
        if hasattr(engine, "apply_infer_device"):
            engine.apply_infer_device(getattr(self, "_infer_device_pref", "auto"))
        if hasattr(engine, "apply_precision_mode"):
            engine.apply_precision_mode(getattr(self, "_precision_pref", "auto"))
        if hasattr(engine, "apply_cuda_graph_enabled"):
            engine.apply_cuda_graph_enabled(
                bool(getattr(self, "_cuda_graph_pref", True)) and os.environ.get("RVC_CUDA_GRAPH") != "0"
            )
        self.btn_start.setEnabled(True)
        self._stop_load_spinner()
        if self._modern and not self.running:
            self.btn_start.setText("▶  开始变声")
        self.append_log("引擎就绪（推理设备：%s）" % engine._describe_device(engine.rvc_config.device))
        if hasattr(self, "chk_auto_start") and self.chk_auto_start.isChecked():
            QTimer.singleShot(120, self.start_engine)

    def _fill_infer_devices(self):
        if not hasattr(self, "gpu_combo") or self.engine is None:
            return
        pref = getattr(self, "_infer_device_pref", "auto") or "auto"
        items = self.engine.list_infer_devices() if hasattr(self.engine, "list_infer_devices") else [("auto", "自动选择（默认最佳显卡）")]
        self.gpu_combo.blockSignals(True)
        self.gpu_combo.clear()
        sel_idx = 0
        for idx, (key, label) in enumerate(items):
            self.gpu_combo.addItem(label, key)
            if key == pref:
                sel_idx = idx
        self.gpu_combo.setCurrentIndex(sel_idx)
        self.gpu_combo.blockSignals(False)

    def _on_infer_device_changed(self, _idx):
        if not hasattr(self, "gpu_combo"):
            return
        pref = str(self.gpu_combo.currentData() or "auto")
        self._infer_device_pref = pref
        self._save_settings()
        if self.running:
            self.lbl_restart.setText("推理显卡已修改，重启音频后生效")
            self.lbl_restart.setVisible(True)
        elif self.engine is not None and hasattr(self.engine, "apply_infer_device"):
            self.engine.apply_infer_device(pref)

    def _sync_precision_combo(self):
        if not hasattr(self, "precision_combo"):
            return
        pref = str(getattr(self, "_precision_pref", "auto") or "auto").strip().lower()
        self.precision_combo.blockSignals(True)
        idx = self.precision_combo.findData(pref)
        self.precision_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.precision_combo.blockSignals(False)

    def _on_precision_changed(self, _idx):
        if not hasattr(self, "precision_combo"):
            return
        pref = str(self.precision_combo.currentData() or "auto").strip().lower()
        self._precision_pref = pref
        self._save_settings()
        if self.running:
            self.lbl_restart.setText("推理精度已修改，重启音频后生效")
            self.lbl_restart.setVisible(True)
        elif self.engine is not None and hasattr(self.engine, "apply_precision_mode"):
            self.engine.apply_precision_mode(pref)

    def _sync_cuda_graph_checkbox(self):
        if not hasattr(self, "chk_cuda_graph"):
            return
        safe_forced = (os.environ.get("RVC_CUDA_GRAPH") == "0")
        en = bool(getattr(self, "_cuda_graph_pref", True)) and (not safe_forced)
        self.chk_cuda_graph.blockSignals(True)
        self.chk_cuda_graph.setChecked(en)
        self.chk_cuda_graph.blockSignals(False)

    def _on_cuda_graph_toggled(self, checked):
        self._cuda_graph_pref = bool(checked)
        self._save_settings()
        if self.running:
            self.lbl_restart.setText("CUDA Graph 设置已修改，重启音频后生效")
            self.lbl_restart.setVisible(True)
        elif self.engine is not None and hasattr(self.engine, "apply_cuda_graph_enabled"):
            self.engine.apply_cuda_graph_enabled(bool(checked))

    def _tick_load_spinner(self):
        if self.engine is not None or not hasattr(self, "btn_start"):
            self._stop_load_spinner()
            return
        self._load_anim_deg = (self._load_anim_deg + 30) % 360
        self.btn_start.setIcon(make_spinner_icon(self._load_anim_deg, T["SECOND"]))

    def _stop_load_spinner(self):
        tmr = getattr(self, "_load_anim_timer", None)
        if tmr is not None:
            tmr.stop()
        if hasattr(self, "btn_start"):
            self.btn_start.setIcon(QIcon())

    def _on_engine_failed(self, message):
        self.append_log("引擎加载失败：%s" % message)
        self._stop_load_spinner()
        if self._modern:
            self.btn_start.setText("引擎加载失败 · 见日志")
        QMessageBox.critical(self, "引擎加载失败", message)

    def _on_engine_error(self, message, is_cuda):
        # 引擎的声卡回调在 PortAudio 线程里触发，用信号切回界面线程
        self.engine_error.emit(str(message), bool(is_cuda))

    def _handle_engine_error(self, message, is_cuda):
        self._cancel_index_request()
        self.running = False
        self._active_route = None
        self.status_timer.stop()
        self.device_timer.stop()
        self.wave_timer.stop()
        self._formant_timer.stop()
        self._hot_model_timer.stop()
        self._pending_formant = None
        self._hot_pending = None
        self._apply_run_ui(False, "●  已停止")
        self.append_log("音频回调异常：%s" % message)
        self._log_config_failure(message, cuda=is_cuda)
        crash_log = os.path.join(RVC_DIR, "logs", "realtime_crash.log")
        self.append_log("详细堆栈：%s" % crash_log)
        if is_cuda:
            if getattr(self, "_cuda_graph_pref", True):
                self._cuda_graph_pref = False
                self._sync_cuda_graph_checkbox()
                self._save_settings()
                self.append_log("检测到 CUDA 异常，已自动关闭 CUDA Graph 加速（下次启动生效，避免反复触发 TDR 黑屏）")
            QMessageBox.critical(
                self, "GPU 出错（音频已自动停止）",
                "GPU 推理检测到 CUDA 错误：%s\n\n"
                "GPU 上下文已经失效，本进程无法继续推理。\n"
                "已自动为你关闭「CUDA Graph 加速」，请完全关闭 RVC Studio 后重新打开（不要只点开始）。\n\n"
                "完整堆栈已写入：\n%s"
                % (message, crash_log))
        else:
            QMessageBox.warning(
                self, "音频已停止",
                "音频处理异常：%s\n\n已自动停止音频（不一定是声卡问题，请先查看上方报错信息）。\n"
                "完整堆栈已写入：\n%s" % (message, crash_log))

    def _build_titlebar(self):
        bar = QWidget()
        bar.setObjectName("titleBar")
        bar.setFixedHeight(34)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 6, 12, 0)
        lay.setSpacing(4)
        self.lbl_page_title = QLabel("主控台")
        self.lbl_page_title.setObjectName("pageTitle")
        lay.addWidget(self.lbl_page_title)
        lay.addStretch(1)
        self.btn_theme = ThemeToggleButton(dark=False)
        self.btn_theme.setFixedSize(28, 24)
        self.btn_theme.setToolTip("切换黑夜 / 暖纸模式")
        self.btn_theme.clicked.connect(self._toggle_theme)
        sep = QFrame()
        sep.setObjectName("divider")
        sep.setFixedSize(1, 12)
        self.btn_mini = MiniModeButton()
        self.btn_mini.setFixedSize(28, 24)
        self.btn_mini.setToolTip("切到 Mini 置顶小条")
        self.btn_mini.clicked.connect(self._enter_mini_mode)
        b_min = QPushButton("−")
        b_min.setObjectName("winCtrl")
        b_min.setFixedSize(28, 24)
        b_min.setCursor(Qt.PointingHandCursor)
        b_min.setToolTip("最小化")
        b_min.clicked.connect(self.showMinimized)
        self.btn_max = QPushButton("□")
        self.btn_max.setObjectName("winCtrl")
        self.btn_max.setFixedSize(28, 24)
        self.btn_max.setCursor(Qt.PointingHandCursor)
        self.btn_max.setToolTip("最大化")
        self.btn_max.clicked.connect(self._toggle_maximize)
        b_cls = QPushButton("×")
        b_cls.setObjectName("winClose")
        b_cls.setFixedSize(28, 24)
        b_cls.setCursor(Qt.PointingHandCursor)
        b_cls.setToolTip("关闭")
        b_cls.clicked.connect(self.close)
        lay.addWidget(self.btn_theme)
        lay.addSpacing(2)
        lay.addWidget(sep)
        lay.addSpacing(2)
        lay.addWidget(self.btn_mini)
        lay.addWidget(b_min)
        lay.addWidget(self.btn_max)
        lay.addWidget(b_cls)
        return bar

    def _toggle_maximize(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self._sync_max_state()

    def _sync_max_state(self):
        mx = self.isMaximized()
        if hasattr(self, "_outer_layout"):
            m = 0 if mx else 12
            self._outer_layout.setContentsMargins(m, m, m, m)
        if hasattr(self, "btn_max"):
            self.btn_max.setText("❐" if mx else "□")
            self.btn_max.setToolTip("还原" if mx else "最大化")
        if hasattr(self, "_shadow_root"):
            self._shadow_root.update()

    def _toggle_theme(self):
        self._apply_theme("dark" if self.theme == "light" else "light", animate=True)
        self._save_settings()

    def _clear_overlay_ref(self, holder, ov):
        if getattr(holder, "_theme_overlay", None) is ov:
            holder._theme_overlay = None

    def _apply_theme(self, name, animate=False):
        name = "dark" if name == "dark" else "light"
        old_pm = None
        mini_old_pm = None
        tray_old_pm = None
        tray_origin = None
        pop = getattr(self, "_tray_popover", None)
        if animate and name != self.theme:
            if hasattr(self, "_shell_frame") and self.isVisible() and self._shell_frame.width() > 0:
                old_pm = self._shell_frame.grab()
                if self._theme_overlay is not None:
                    self._theme_overlay.abort()
                    self._theme_overlay = None
            if (
                hasattr(self, "mini_bar") and self.mini_bar is not None
                and self.mini_bar.isVisible() and hasattr(self.mini_bar, "_shell_box")
                and self.mini_bar._shell_box.width() > 0
            ):
                mini_old_pm = self.mini_bar._shell_box.grab()
                if self.mini_bar._theme_overlay is not None:
                    self.mini_bar._theme_overlay.abort()
                    self.mini_bar._theme_overlay = None
            if (
                pop is not None and pop.isVisible()
                and hasattr(pop, "_shell_box") and pop._shell_box.width() > 0
            ):
                if pop._btn_theme is not None:
                    tray_origin = pop._btn_theme.mapTo(
                        pop._shell_box, pop._btn_theme.rect().center()
                    )
                else:
                    tray_origin = QPointF(pop._shell_box.width() - 24.0, 24.0)
                tray_old_pm = pop._shell_box.grab()
                if pop._theme_overlay is not None:
                    pop._theme_overlay.abort()
                    pop._theme_overlay = None

        self.theme = name
        T.clear()
        T.update(THEMES[name])
        tick_path = make_tick_icon(
            os.path.join(tempfile.gettempdir(), f"rvc_qt_tick_{name}.png"),
            T["TICK"],
        )
        arrow_path = make_arrow_icon(
            os.path.join(tempfile.gettempdir(), f"rvc_qt_arrow_{name}.png"),
            T["SECOND"],
        )
        app = QApplication.instance()
        if app is not None:
            pal = app.palette()
            pal.setColor(QPalette.PlaceholderText, QColor(T["HELPER"]))
            app.setPalette(pal)
            app.setStyleSheet(build_qss(T, tick_path, arrow_path))
        if hasattr(self, "_shadow_root") and self._shadow_root is not None:
            self._shadow_root.update()
        if hasattr(self, "btn_theme"):
            self.btn_theme.set_dark(name == "dark")
            self.btn_theme.setToolTip("切换到暖纸浅色模式" if name == "dark" else "切换到炭黑夜间模式")
        self._update_pin_button(self.pth_combo.currentText() if hasattr(self, "pth_combo") else "")
        self._refresh_nav_icons()
        if self._modern and self.engine is None and getattr(self, "_load_anim_timer", None) is not None and self._load_anim_timer.isActive():
            self.btn_start.setIcon(make_spinner_icon(self._load_anim_deg, T["SECOND"]))
        if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None:
            self.fx_rack_page.apply_theme(T)
        for w in self.findChildren(QWidget):
            _safe_update_widget(w)
        if hasattr(self, "mini_bar") and self.mini_bar is not None:
            self.mini_bar._sync_route(self.rb_monitor.isChecked())
            for w in self.mini_bar.findChildren(QWidget):
                _safe_update_widget(w)
            _safe_update_widget(self.mini_bar)
        if pop is not None and pop.isVisible():
            pop.refresh_theme()

        if old_pm is not None:
            origin = self.btn_theme.mapTo(self._shell_frame, self.btn_theme.rect().center())
            ov = ThemeTransitionOverlay(
                self._shell_frame, old_pm, origin,
                to_dark=(name == "dark"), corner_radius=16.0, duration=460,
            )
            ov.destroyed.connect(lambda _o=None, h=self, o=ov: self._clear_overlay_ref(h, o))
            self._theme_overlay = ov
            ov.start()
        if mini_old_pm is not None:
            mb = self.mini_bar._shell_box
            m_origin = QPointF(mb.width() - 24.0, 16.0)
            mov = ThemeTransitionOverlay(
                mb, mini_old_pm, m_origin,
                to_dark=(name == "dark"), corner_radius=14.0, duration=340,
            )
            mov.destroyed.connect(lambda _o=None, h=self.mini_bar, o=mov: self._clear_overlay_ref(h, o))
            self.mini_bar._theme_overlay = mov
            mov.start()
        if tray_old_pm is not None and pop is not None and pop.isVisible():
            tb = pop._shell_box
            tov = ThemeTransitionOverlay(
                tb, tray_old_pm, tray_origin,
                to_dark=(name == "dark"), corner_radius=14.0, duration=380,
            )
            tov.destroyed.connect(lambda _o=None, h=pop, o=tov: self._clear_overlay_ref(h, o))
            pop._theme_overlay = tov
            tov.start()

    def changeEvent(self, event):
        if event.type() == event.Type.WindowStateChange:
            self._sync_max_state()
        super().changeEvent(event)

    def nativeEvent(self, eventType, message):
        """Windows 无边框窗体四边/四角原生拖拽缩放（支持 4K 任意 DPI 缩放与多屏负坐标）。"""
        if (
            _WIN_USER32 is not None
            and not self.isMaximized()
            and eventType in (b"windows_generic_MSG", "windows_generic_MSG")
        ):
            try:
                msg = _win_wintypes.MSG.from_address(int(message))
                if msg.message == 0x0084:  # WM_NCHITTEST
                    x = _win_ctypes.c_short(msg.lParam & 0xFFFF).value
                    y = _win_ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
                    rc = _win_wintypes.RECT()
                    if _WIN_USER32.GetWindowRect(int(msg.hWnd), _win_ctypes.byref(rc)):
                        dpr = max(1.0, float(self.devicePixelRatioF()))
                        # 外缘 12px 投影 + 内缘 6px 抓手区，兼顾精准缩放与不误触内部按钮
                        pad = int(round(18 * dpr))
                        on_l = x < rc.left + pad
                        on_r = x >= rc.right - pad
                        on_t = y < rc.top + pad
                        on_b = y >= rc.bottom - pad
                        if on_t and on_l:
                            return True, 13  # HTTOPLEFT
                        if on_t and on_r:
                            return True, 14  # HTTOPRIGHT
                        if on_b and on_l:
                            return True, 16  # HTBOTTOMLEFT
                        if on_b and on_r:
                            return True, 17  # HTBOTTOMRIGHT
                        if on_l:
                            return True, 10  # HTLEFT
                        if on_r:
                            return True, 11  # HTRIGHT
                        if on_t:
                            return True, 12  # HTTOP
                        if on_b:
                            return True, 15  # HTBOTTOM
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def resizeEvent(self, event):
        if getattr(self, "_theme_overlay", None) is not None:
            self._theme_overlay.abort()
            self._theme_overlay = None
        super().resizeEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() <= 46:
            self._toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() <= 68:
            if self.isMaximized():
                self.showNormal()
                self._sync_max_state()
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    # ---------- sidebar ----------
    def _build_sidebar(self):
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(226)
        lay = QVBoxLayout(side)
        if self._modern:
            lay.setContentsMargins(14, 15, 14, 12)
            lay.setSpacing(10)
        else:
            lay.setContentsMargins(14, 18, 14, 14)
            lay.setSpacing(12)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        ico = QLabel()
        ico.setPixmap(make_app_icon().pixmap(30, 30))
        ico.setFixedSize(30, 30)
        brand = QVBoxLayout()
        brand.setSpacing(1)
        title_line = QHBoxLayout()
        title_line.setContentsMargins(0, 0, 0, 0)
        title_line.setSpacing(6)
        t = QLabel("RVC Studio")
        t.setObjectName("brandTitle")
        self.btn_upd_badge = QPushButton("")
        self.btn_upd_badge.setObjectName("statusPill")
        set_widget_prop(self.btn_upd_badge, "state", "active")
        self.btn_upd_badge.setStyleSheet("padding: 1px 6px; font-size: 10px; border-radius: 8px;")
        self.btn_upd_badge.setCursor(Qt.PointingHandCursor)
        self.btn_upd_badge.setToolTip("点击前往查看更新与切换版本")
        self.btn_upd_badge.setVisible(False)
        self.btn_upd_badge.clicked.connect(self._jump_to_update_card)
        title_line.addWidget(t)
        title_line.addWidget(self.btn_upd_badge)
        title_line.addStretch(1)
        s = QLabel("Voice Workbench · %s" % APP_VERSION)
        s.setObjectName("sectionHint")
        brand.addLayout(title_line)
        brand.addWidget(s)
        brand_row.addWidget(ico)
        brand_row.addLayout(brand, 1)
        lay.addLayout(brand_row)

        self.btn_start = QPushButton("▶  开始变声")
        self.btn_start.setObjectName("primary")
        if self._modern:
            self.btn_start.setProperty("modern", "true")
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self._toggle_running)
        lay.addWidget(self.btn_start)

        nav_box = QVBoxLayout()
        nav_box.setSpacing(2 if self._modern else 3)
        self.nav_buttons = []
        self._nav_icon_kinds = ["studio", "fx", "device", "perf"]
        nav_items = ("主控台", "效果机架", "音频设备", "性能与日志")
        if self._modern:
            nav_items = nav_items + ("设置",)
            self._nav_icon_kinds.append("settings")
        for idx, text in enumerate(nav_items):
            b = QPushButton((" " + text) if self._modern else text)
            b.setObjectName("navBtn")
            if self._modern:
                b.setProperty("modern", "true")
                b.setIconSize(QSize(15, 15))
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, i=idx: self._switch_page(i))
            nav_box.addWidget(b)
            self.nav_buttons.append(b)
        lay.addLayout(nav_box)

        div = QFrame()
        div.setObjectName("divider")
        div.setFixedHeight(1)
        lay.addWidget(div)

        mhead = QHBoxLayout()
        mhead.setSpacing(4)
        mlab = QLabel("模型")
        mlab.setObjectName("pageTitle")
        self.btn_pin_cur = QPushButton("★")
        self.btn_pin_cur.setObjectName("ghost")
        self.btn_pin_cur.setFixedSize(24, 22)
        self.btn_pin_cur.setStyleSheet("padding: 0; font-size: 11px;")
        self.btn_pin_cur.setToolTip("置顶 / 取消置顶当前模型")
        self.btn_pin_cur.clicked.connect(lambda: self._toggle_pin_model(self.pth_combo.currentText()))
        self.btn_model_dirs = QPushButton("目录")
        self.btn_model_dirs.setObjectName("ghost")
        self.btn_model_dirs.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        self.btn_model_dirs.setToolTip("管理额外模型文件夹（支持多目录递归扫描与子文件夹分类）")
        self.btn_model_dirs.setCursor(Qt.PointingHandCursor)
        self.btn_model_dirs.clicked.connect(self._manage_model_dirs)
        btn_pth = QPushButton("浏览")
        btn_pth.setObjectName("ghost")
        btn_pth.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        btn_pth.setToolTip("浏览单个 .pth 模型文件")
        btn_pth.clicked.connect(self._browse_pth)
        mhead.addWidget(mlab)
        mhead.addStretch(1)
        mhead.addWidget(self.btn_pin_cur)
        mhead.addWidget(self.btn_model_dirs)
        mhead.addWidget(btn_pth)
        lay.addLayout(mhead)

        self.model_search = QLineEdit()
        self.model_search.setObjectName("modelSearch")
        self.model_search.setPlaceholderText("搜索模型、分类或别名…")
        self.model_search.setClearButtonEnabled(True)
        self.model_search.textChanged.connect(lambda _t: self._rebuild_model_list())
        lay.addWidget(self.model_search)

        self.cat_combo = QComboBox()
        self.cat_combo.setObjectName("modelCatCombo")
        self.cat_combo.setToolTip("按子文件夹分类筛选模型")
        self.cat_combo.currentIndexChanged.connect(self._on_category_changed)
        self.cat_combo.setVisible(False)
        lay.addWidget(self.cat_combo)

        self.pth_combo = QComboBox()
        self.pth_combo.setEditable(True)
        self.pth_combo.setVisible(False)
        self.pth_combo.currentTextChanged.connect(self._on_model_changed)

        self.model_list = QListWidget()
        self.model_list.setObjectName("modelList")
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.model_list.setTextElideMode(Qt.ElideRight)
        self.model_list.setToolTip("单击切换 · 右键可置顶常用或改昵称")
        self.model_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.model_list.customContextMenuRequested.connect(self._show_model_menu)
        self.model_list.currentItemChanged.connect(self._on_model_item_changed)
        if self._modern:
            self.model_list.setProperty("modern", "true")
        lay.addWidget(self.model_list, 1)

        self.chk_ckpt = QCheckBox("显示训练检查点")
        self.chk_ckpt.setStyleSheet("font-size: 11px;")
        self.chk_ckpt.toggled.connect(lambda _v: self._fill_models())
        if not self._modern:
            lay.addWidget(self.chk_ckpt)

        self.lbl_side_stat = QLabel("待机 · 延迟 0 ms · 溢出 0")
        self.lbl_side_stat.setObjectName("sideStat")
        lay.addWidget(self.lbl_side_stat)
        return side

    def _switch_page(self, index):
        self.pages.setCurrentIndex(index)
        titles = ("主控台", "效果机架", "音频设备与路由", "性能与日志", "设置")
        if hasattr(self, "lbl_page_title") and 0 <= index < len(titles):
            self.lbl_page_title.setText(titles[index])
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._refresh_nav_icons(active_index=index)
        if index == 3 and self.running:
            self._poll_status()

    def _refresh_nav_icons(self, active_index=None):
        if not self._modern or not hasattr(self, "nav_buttons"):
            return
        cur = self.pages.currentIndex() if active_index is None else active_index
        kinds = getattr(self, "_nav_icon_kinds", ())
        for i, btn in enumerate(self.nav_buttons):
            if i < len(kinds):
                col = T["INK"] if i == cur else T["SECOND"]
                btn.setIcon(make_nav_icon(kinds[i], col))

    def _model_display_name(self, fname):
        if not fname:
            return "未选择模型"
        alias = (self.model_aliases.get(fname) or "").strip()
        if alias:
            return alias
        return os.path.splitext(os.path.basename(fname))[0]

    def _on_model_item_changed(self, cur, _prev):
        if cur is None:
            return
        real = cur.data(Qt.UserRole)
        if real and real != self.pth_combo.currentText():
            self.pth_combo.setCurrentText(real)

    def _toggle_pin_model(self, fname):
        if not fname:
            return
        if fname in self.pinned_models:
            self.pinned_models.remove(fname)
        else:
            self.pinned_models.insert(0, fname)
        self._rebuild_model_list()
        self._save_settings()

    def _rename_model_alias(self, fname):
        if not fname:
            return
        cur = self.model_aliases.get(fname) or os.path.splitext(os.path.basename(fname))[0]
        text, ok = QInputDialog.getText(
            self, "设置模型显示昵称",
            "仅修改界面显示名称（不改动磁盘文件 %s）：" % os.path.basename(fname),
            text=cur,
        )
        if not ok:
            return
        text = text.strip()
        if text and text != os.path.splitext(os.path.basename(fname))[0]:
            self.model_aliases[fname] = text
        else:
            self.model_aliases.pop(fname, None)
        self._rebuild_model_list()
        if fname == self.pth_combo.currentText() and hasattr(self, "lbl_hero_model"):
            self.lbl_hero_model.setText(self._model_display_name(fname))
        self._save_settings()

    def _manage_model_dirs(self):
        dlg = ModelDirsDialog(self, self.extra_model_dirs, dark=(self.theme == "dark"))
        if dlg.exec() != QDialog.Accepted:
            return
        self.extra_model_dirs = dlg.dirs()
        self._update_dir_button_hint()
        self._fill_models()
        self._save_settings()
        self.append_log(
            "模型目录已更新（额外目录 %d 个，当前共扫描 %d 个模型）"
            % (len(self.extra_model_dirs), len(self._all_models))
        )

    def _update_dir_button_hint(self):
        if not hasattr(self, "btn_model_dirs"):
            return
        n = len(self.extra_model_dirs)
        self.btn_model_dirs.setText(("目录·%d" % n) if n else "目录")
        tip = "管理额外模型文件夹（支持多目录递归扫描与子文件夹分类）"
        if n:
            tip += "\n当前额外目录：\n" + "\n".join(self.extra_model_dirs)
        self.btn_model_dirs.setToolTip(tip)

    def _open_model_location(self, fname):
        abs_p = self._resolve_model_file(fname)
        if not abs_p or not os.path.exists(abs_p):
            return
        try:
            subprocess.Popen(["explorer", "/select," + os.path.normpath(abs_p)])
        except OSError:
            try:
                os.startfile(os.path.dirname(abs_p))
            except OSError:
                pass

    def _on_category_changed(self, _idx):
        if not hasattr(self, "cat_combo"):
            return
        self._model_category_filter = str(self.cat_combo.currentData() or "")
        self._rebuild_model_list()

    def _show_model_menu(self, pos):
        item = self.model_list.itemAt(pos)
        if item is None:
            return
        fname = item.data(Qt.UserRole)
        if not fname:
            return
        menu = _style_popup_menu(QMenu(self))
        pinned = fname in self.pinned_models
        act_pin = menu.addAction("☆  取消置顶常用" if pinned else "★  置顶到常用")
        act_ren = menu.addAction("✎  设置显示昵称…")
        act_rst = menu.addAction("↺  恢复默认名称") if fname in self.model_aliases else None
        menu.addSeparator()
        act_dir = menu.addAction("📂  打开所在文件夹")
        chosen = menu.exec(self.model_list.mapToGlobal(pos))
        if chosen == act_pin:
            self._toggle_pin_model(fname)
        elif chosen == act_ren:
            self._rename_model_alias(fname)
        elif act_rst is not None and chosen == act_rst:
            self.model_aliases.pop(fname, None)
            self._rebuild_model_list()
            if fname == self.pth_combo.currentText() and hasattr(self, "lbl_hero_model"):
                self.lbl_hero_model.setText(self._model_display_name(fname))
            self._save_settings()
        elif chosen == act_dir:
            self._open_model_location(fname)

    def _rebuild_model_list(self):
        if not hasattr(self, "model_list"):
            return
        q = (self.model_search.text() if hasattr(self, "model_search") else "").strip().lower()
        all_names = list(self._all_models)
        cur = self.pth_combo.currentText()
        if cur and cur not in all_names:
            all_names.append(cur)

        cat_counts = {}
        for fn in all_names:
            c = self._model_categories.get(fn) or "默认目录"
            cat_counts[c] = cat_counts.get(c, 0) + 1
        cat_keys = sorted(
            cat_counts.keys(),
            key=lambda c: (1 if c in ("默认目录", "外部文件") else 0, c.lower()),
        )
        has_cats = len(cat_keys) >= 2 or (len(cat_keys) == 1 and cat_keys[0] not in ("默认目录", "外部文件"))
        if hasattr(self, "cat_combo"):
            if self._model_category_filter and self._model_category_filter not in cat_counts:
                self._model_category_filter = ""
            self.cat_combo.blockSignals(True)
            self.cat_combo.clear()
            self.cat_combo.addItem("全部分类 (%d)" % len(all_names), "")
            for c in cat_keys:
                self.cat_combo.addItem("%s (%d)" % (c, cat_counts[c]), c)
            pos = self.cat_combo.findData(self._model_category_filter)
            self.cat_combo.setCurrentIndex(pos if pos >= 0 else 0)
            self.cat_combo.setVisible(has_cats)
            self.cat_combo.blockSignals(False)

        cat_filter = self._model_category_filter if has_cats else ""

        def matches(fn):
            cat = self._model_categories.get(fn) or "默认目录"
            if cat_filter and cat != cat_filter:
                return False
            if not q:
                return True
            disp = self._model_display_name(fn).lower()
            return q in fn.lower() or q in disp or q in cat.lower()

        pinned = [m for m in self.pinned_models if m in all_names and matches(m)]
        others = [m for m in all_names if m not in pinned and matches(m)]

        self.model_list.blockSignals(True)
        self.model_list.clear()

        def add_sep(label):
            sep = QListWidgetItem(label)
            sep.setFlags(Qt.NoItemFlags)
            self.model_list.addItem(sep)

        def add_model(fn, star=False):
            txt, tip = self._format_model_item(fn, star=star)
            it = QListWidgetItem(txt)
            it.setData(Qt.UserRole, fn)
            it.setToolTip(tip)
            self.model_list.addItem(it)

        if pinned:
            add_sep("常用置顶 · %d" % len(pinned))
            for m in pinned:
                add_model(m, star=True)
        if others:
            if has_cats and not cat_filter:
                groups = {}
                for m in others:
                    c = self._model_categories.get(m) or "默认目录"
                    groups.setdefault(c, []).append(m)
                for c in cat_keys:
                    items = groups.get(c)
                    if not items:
                        continue
                    add_sep("%s · %d" % (c, len(items)))
                    for m in sorted(items, key=lambda x: self._model_display_name(x).lower()):
                        add_model(m, star=False)
            else:
                if pinned:
                    add_sep(cat_filter if cat_filter else "全部模型")
                for m in sorted(others, key=lambda x: self._model_display_name(x).lower()):
                    add_model(m, star=False)
        self.model_list.blockSignals(False)
        self._sync_model_list_selection(cur)
        self._update_pin_button(cur)

    def _format_model_item(self, fn, star=False):
        disp = self._model_display_name(fn)
        preset = self.model_presets.get(fn) if isinstance(self.model_presets, dict) else None
        has_p = isinstance(preset, dict) and bool(preset)
        badge = ""
        p_tip = ""
        if has_p:
            if "pitch" in preset:
                badge = " · %+d" % int(preset["pitch"])
            else:
                badge = " · 已调"
            parts = []
            if "pitch" in preset:
                parts.append("音调 %+d st" % int(preset["pitch"]))
            if "formant" in preset:
                parts.append("粗细 %+.2f" % (int(preset["formant"]) / 100.0))
            if "index_rate" in preset and int(preset["index_rate"]) > 0:
                parts.append("索引 %d%%" % int(preset["index_rate"]))
            p_tip = "已保存预设：%s\n" % (" · ".join(parts) if parts else "%d 项" % len(preset))
        prefix = "★ " if star else ("● " if has_p else "")
        txt = "%s%s%s" % (prefix, disp, badge)
        cat = self._model_categories.get(fn) or ""
        tip = (("分类：%s\n" % cat) if cat else "") + p_tip + "%s\n右键：置顶常用 / 改昵称 / 打开文件夹" % fn
        return txt, tip

    def _refresh_model_item_badge(self, fn):
        if not fn or not hasattr(self, "model_list"):
            return
        star = fn in self.pinned_models
        txt, tip = self._format_model_item(fn, star=star)
        for i in range(self.model_list.count()):
            it = self.model_list.item(i)
            if it is not None and it.data(Qt.UserRole) == fn:
                if it.text() != txt:
                    it.setText(txt)
                it.setToolTip(tip)
                break

    def _update_pin_button(self, fname):
        if not hasattr(self, "btn_pin_cur"):
            return
        pinned = bool(fname and fname in self.pinned_models)
        self.btn_pin_cur.setText("★" if pinned else "☆")
        self.btn_pin_cur.setStyleSheet(
            f"padding: 0; font-size: 12px; color: {T['AMBER'] if pinned else T['HELPER']};"
        )

    @staticmethod
    def _is_under_dir(path, root):
        try:
            return os.path.commonpath([os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(root))]) == os.path.normcase(os.path.abspath(root))
        except ValueError:
            return False

    @staticmethod
    def _file_identity(path):
        try:
            st = os.stat(path)
            if st.st_ino:
                return (st.st_dev, st.st_ino)
        except OSError:
            pass
        return os.path.normcase(os.path.abspath(path))

    def _resolve_model_file(self, name):
        val = (name or "").strip()
        if not val:
            return ""
        return val if os.path.isabs(val) else os.path.join(WEIGHTS_DIR, val.replace("/", os.sep))

    def _infer_model_category(self, path, rel_in_weights=None):
        if rel_in_weights is not None:
            return rel_in_weights.split("/", 1)[0] if "/" in rel_in_weights else ""
        for d in self.extra_model_dirs:
            if d and os.path.isdir(d) and self._is_under_dir(path, d):
                rel = os.path.relpath(path, d).replace("\\", "/")
                if "/" in rel:
                    return rel.split("/", 1)[0]
                return os.path.basename(os.path.normpath(d)) or "外部目录"
        return "外部文件"

    def _browse_pth(self):
        start = self.extra_model_dirs[0] if (self.extra_model_dirs and os.path.isdir(self.extra_model_dirs[0])) else WEIGHTS_DIR
        path, _ = QFileDialog.getOpenFileName(self, "选择 .pth 模型", start, "RVC 模型 (*.pth)")
        if not path:
            return
        path = os.path.normpath(path)
        if self._is_under_dir(path, WEIGHTS_DIR):
            name = os.path.relpath(path, WEIGHTS_DIR).replace("\\", "/")
            cat = self._infer_model_category(path, rel_in_weights=name)
        else:
            name = path
            cat = self._infer_model_category(path)
        if cat:
            self._model_categories[name] = cat
        if self.pth_combo.findText(name) < 0:
            self.pth_combo.addItem(name)
            if name not in self._all_models:
                self._all_models.append(name)
            self._rebuild_model_list()
        self.pth_combo.setCurrentText(name)

    def _resolve_index_file(self, idx_text):
        val = (idx_text or "").strip()
        if not val or val == "（不使用索引）":
            return ""
        return val if os.path.isabs(val) else os.path.join(RVC_DIR, val.replace("/", os.sep))

    def _set_index_combo_text(self, idx_text):
        if not hasattr(self, "index_combo"):
            return
        val = (idx_text or "").strip() or "（不使用索引）"
        self.index_combo.blockSignals(True)
        if val != "（不使用索引）" and self.index_combo.findText(val) < 0:
            self.index_combo.addItem(val)
        pos = self.index_combo.findText(val)
        if pos >= 0:
            self.index_combo.setCurrentIndex(pos)
        else:
            self.index_combo.setCurrentIndex(0)
        self.index_combo.blockSignals(False)

    def _browse_index(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 .index 索引", LOGS_DIR, "索引 (*.index)")
        if not path:
            return
        path = os.path.normpath(path)
        name = os.path.relpath(path, RVC_DIR).replace("\\", "/") if self._is_under_dir(path, RVC_DIR) else path
        if self.index_combo.findText(name) < 0:
            self.index_combo.addItem(name)
        self.index_combo.setCurrentText(name)

    def _sync_model_list_selection(self, name):
        if not hasattr(self, "model_list"):
            return
        self.model_list.blockSignals(True)
        found = None
        for i in range(self.model_list.count()):
            it = self.model_list.item(i)
            if it is not None and it.data(Qt.UserRole) == name:
                found = it
                break
        if found is not None:
            self.model_list.setCurrentItem(found)
        else:
            self.model_list.clearSelection()
        self.model_list.blockSignals(False)

    def _fill_models(self):
        show_ckpt = self.chk_ckpt.isChecked()
        weights = []
        model_cats = {}
        seen_inodes = {}
        dir_pth_counts = {}
        indexes = []
        seen_idx = set()

        def _add_index(full, rel_to_rvc):
            if "trained_" in os.path.basename(full).lower():
                return
            fid = self._file_identity(full)
            if fid in seen_idx:
                return
            seen_idx.add(fid)
            indexes.append(os.path.relpath(full, RVC_DIR).replace("\\", "/") if rel_to_rvc else full)

        def _walk_root(root_dir, is_default):
            if not root_dir or not os.path.isdir(root_dir):
                return
            root_base = os.path.basename(os.path.normpath(root_dir)) or "外部目录"
            for dp, dn, fn in os.walk(root_dir):
                dn[:] = sorted(d for d in dn if d.lower() not in _SKIP_SCAN_DIRS)
                dp_key = os.path.normcase(os.path.abspath(dp))
                for f in sorted(fn):
                    fl = f.lower()
                    if fl.endswith(".index"):
                        _add_index(os.path.normpath(os.path.join(dp, f)), rel_to_rvc=is_default)
                        continue
                    if not fl.endswith(".pth"):
                        continue
                    is_ckpt = bool(re.search(r"_e\d+_s\d+\.pth$", f))
                    if is_ckpt and not show_ckpt:
                        continue
                    full = os.path.normpath(os.path.join(dp, f))
                    if not is_default and not _is_scannable_pth(full):
                        continue
                    if is_default and not os.path.isfile(full):
                        continue
                    if not is_ckpt:
                        dir_pth_counts[dp_key] = dir_pth_counts.get(dp_key, 0) + 1
                    rel = os.path.relpath(full, root_dir).replace("\\", "/")
                    has_sub = "/" in rel
                    cat = rel.split("/", 1)[0] if has_sub else ("" if is_default else root_base)
                    fid = self._file_identity(full)
                    if fid in seen_inodes:
                        prev_key, prev_has_cat = seen_inodes[fid]
                        if (not prev_has_cat) and cat:
                            model_cats[prev_key] = cat
                            seen_inodes[fid] = (prev_key, True)
                        continue
                    key = rel if is_default else full
                    weights.append(key)
                    if cat:
                        model_cats[key] = cat
                    seen_inodes[fid] = (key, bool(cat))

        _walk_root(WEIGHTS_DIR, is_default=True)
        for ed in self.extra_model_dirs:
            _walk_root(ed, is_default=False)

        current = self.pth_combo.currentText().strip()
        for ext in [current] + list(self.pinned_models):
            if ext and ext not in weights and os.path.isabs(ext) and os.path.isfile(ext):
                fid = self._file_identity(ext)
                if fid not in seen_inodes:
                    weights.append(ext)
                    cat = self._infer_model_category(ext)
                    if cat:
                        model_cats[ext] = cat
                    seen_inodes[fid] = (ext, bool(cat))
        weights.sort(key=lambda w: (model_cats.get(w, "\uffff").lower(), os.path.basename(w).lower(), w.lower()))
        self._model_categories = model_cats
        self._dir_pth_counts = dir_pth_counts
        self._all_models = list(weights)
        self.pth_combo.blockSignals(True)
        self.pth_combo.clear()
        self.pth_combo.addItems(weights)
        if current in weights:
            self.pth_combo.setCurrentText(current)
        elif weights:
            self.pth_combo.setCurrentIndex(0)
        self.pth_combo.blockSignals(False)
        self._rebuild_model_list()

        cur_idx = self.index_combo.currentText().strip()
        # WEIGHTS_DIR 与 extra_model_dirs 已在单次 _walk_root 中收集完毕，这里仅补扫 assets/indices 与 logs/*
        idx_dir = os.path.join(RVC_DIR, "assets", "indices")
        if os.path.isdir(idx_dir):
            for dp, dn, fn in os.walk(idx_dir):
                dn[:] = sorted(d for d in dn if d.lower() not in _SKIP_SCAN_DIRS)
                for f in sorted(fn):
                    if f.lower().endswith(".index"):
                        _add_index(os.path.normpath(os.path.join(dp, f)), rel_to_rvc=True)
        for p in sorted(glob.glob(os.path.join(LOGS_DIR, "*", "*.index"))):
            if os.path.isfile(p):
                _add_index(os.path.normpath(p), rel_to_rvc=True)
        indexes.sort(key=lambda s: (os.path.isabs(s), s.lower()))
        extra_idxs = [cur_idx] + [
            str(p.get("index") or "").strip()
            for p in (self.model_presets or {}).values()
            if isinstance(p, dict)
        ]
        for ex in extra_idxs:
            if ex and ex != "（不使用索引）" and ex not in indexes:
                cand_idx = self._resolve_index_file(ex)
                if cand_idx and os.path.isfile(cand_idx):
                    indexes.append(ex)
        self.index_combo.blockSignals(True)
        self.index_combo.clear()
        self.index_combo.addItem("（不使用索引）")
        self.index_combo.addItems(indexes)
        if cur_idx in indexes:
            self.index_combo.setCurrentText(cur_idx)
        self.index_combo.blockSignals(False)
        self._on_model_changed(self.pth_combo.currentText())

    def _find_matching_index(self, model_name):
        stem = os.path.splitext(os.path.basename(model_name or ""))[0].lower()
        raw_exp = re.sub(r"_e\d+_s\d+$", "", stem)
        exp = re.sub(r"_e\d+_s\d+$", "", re.sub(r"_p[+-]?\d+$", "", raw_exp))
        cands = [c for c in dict.fromkeys((raw_exp, exp)) if c]
        if not cands:
            return "（不使用索引）"
        model_abs = self._resolve_model_file(model_name)
        model_dir = os.path.normcase(os.path.abspath(os.path.dirname(model_abs))) if model_abs else ""
        weights_norm = os.path.normcase(os.path.abspath(WEIGHTS_DIR))
        single_model_dir = bool(
            model_dir
            and model_dir != weights_norm
            and self._dir_pth_counts.get(model_dir, 0) <= 1
        )
        best = None
        for i in range(1, self.index_combo.count()):
            item = self.index_combo.itemText(i)
            low = item.lower().replace("\\", "/")
            base = os.path.basename(low)
            idx_abs = self._resolve_index_file(item)
            idx_dir = os.path.normcase(os.path.abspath(os.path.dirname(idx_abs))) if idx_abs else ""
            same_dir = bool(model_dir and idx_dir == model_dir)
            for pri, c in enumerate(cands):
                matched = (
                    base == c + ".index"
                    or base.startswith(c + "_added_")
                    or base.startswith(c + "_")
                    or ("/" + c + "/") in low
                    or ("_" + c + "_v2.index") in base
                    or ("_" + c + "_v1.index") in base
                    or base.endswith("_" + c + ".index")
                )
                if matched:
                    if same_dir:
                        loc_pri = 0
                    elif low.startswith("assets/indices/"):
                        loc_pri = 1
                    elif low.startswith("assets/weights/"):
                        loc_pri = 2
                    elif os.path.isabs(item):
                        loc_pri = 3
                    else:
                        loc_pri = 4
                    score = (pri, loc_pri, low)
                    if best is None or score < best[0]:
                        best = (score, item)
                    break
            else:
                if same_dir and single_model_dir:
                    score = (len(cands), 0, low)
                    if best is None or score < best[0]:
                        best = (score, item)
        return best[1] if best else "（不使用索引）"

    def _enqueue_hot_task(self, fn, label, status_hint=None):
        if not self.running or self.engine is None:
            return
        if self._hot_busy:
            # 按 label 去重并保序排队：同类型连续修改只保留最新值，不同类型（如切算法+切索引）不互踩
            q = getattr(self, "_hot_queue", None)
            if q is None:
                q = []
                self._hot_queue = q
            q[:] = [item for item in q if item[1] != label]
            q.append((fn, label, status_hint))
            return
        if status_hint and hasattr(self, "chip_status"):
            self.chip_status.setText(status_hint)
            set_widget_prop(self.chip_status, "state", "standby")
        w = HotTaskWorker(fn, label, parent=self)
        w.done.connect(self._on_hot_task_done)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._hot_worker = w
        self._hot_busy = True
        w.start()

    def _on_hot_task_done(self, ok, label):
        if ok and label == "切换模型" and self.running:
            # 加载时仍可调整控件，按界面最新值校正。新增的索引任务也走下方队列。
            self._sync_clarity()
            self._sync_loaded_index()
        self._hot_busy = False
        if not ok and label:
            self.append_log("热切换失败：%s" % label)
            if self.running:
                self._log_config_failure(label, index=label.startswith("切换索引"))
        q = getattr(self, "_hot_queue", None)
        if q:
            fn, nxt_label, nxt_hint = q.pop(0)
            self._enqueue_hot_task(fn, nxt_label, nxt_hint)
            return
        if self.running and hasattr(self, "chip_status"):
            self.chip_status.setText("● 运行中")
            set_widget_prop(self.chip_status, "state", "active")

    def _run_hot_model_switch(self):
        if not self.running or self.engine is None:
            return
        pth = self._abs_pth()
        idx = self._abs_index()
        pitch = self.sliders["pitch"].value()
        formant = self.sliders["formant"].value() / 100.0
        rate = self.sliders["index_rate"].value() / 100.0
        rms = self.sliders["rms_mix_rate"].value() / 100.0
        prot = self.sliders["protect"].value() / 100.0 if "protect" in self.sliders else 0.33
        deess = self.sliders["deess"].value() / 100.0
        eq_hi = self.sliders["eq_high"].value()
        vsim = self.sliders["voice_sim"].value() / 100.0
        clarity = self.chk_clarity.isChecked()
        nat = self.sliders["naturalness"].value() / 100.0 if "naturalness" in self.sliders else 0.0
        fx_state = (
            self.fx_rack_page.get_state()
            if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None
            else None
        )
        eng = self.engine

        def _do_switch():
            ok = eng.hot_switch_model(pth, idx, pitch, formant, rate, clarity=clarity)
            if ok:
                eng._apply_slider("rms_mix_rate", rms)
                eng._apply_slider("protect", prot)
                if fx_state is not None and hasattr(eng, "set_fx_rack_state"):
                    eng.set_fx_rack_state(fx_state)
                else:
                    eng._apply_slider("deess", deess)
                    eng.set_eq_high(eq_hi)
                    eng.set_voice_sim(vsim)
                if hasattr(eng, "set_naturalness"):
                    eng.set_naturalness(nat)
            return ok

        self._enqueue_hot_task(
            _do_switch,
            "切换模型",
            "● 切换模型中…",
        )

    def _on_engine_changed(self, _index):
        if self.running or self._starting or self.cmb_engine.currentData() is None:
            blocked = self.cmb_engine.blockSignals(True)
            self.cmb_engine.setCurrentIndex(self.cmb_engine.findData(self._engine_pref))
            self.cmb_engine.blockSignals(blocked)
            return
        self._engine_pref = self.cmb_engine.currentData()
        self._sync_engine_picker()
        self._schedule_save_settings()

    def _sync_engine_picker(self):
        # 保留各控件的值。仅按当前实时处理链标出可用的参数。
        studio = self._engine_pref == STUDIO
        native = self._engine_pref == NATIVE
        editable = not self.running and not self._starting
        self.cmb_engine.setEnabled(editable)
        requested = "pm" if self.rb_pm.isChecked() else ("fcpe" if self.rb_fcpe.isChecked() else "rmvpe")
        fallback = studio and requested not in self._studio_pitches
        for pitch, button in (("pm", self.rb_pm), ("rmvpe", self.rb_rmvpe), ("fcpe", self.rb_fcpe)):
            button.setVisible(pitch in self._studio_pitches)
        self._pitch_bar.setVisible(studio and bool(self._studio_pitches))
        self._dialogue_button.setToolTip(
            "应用音调 +13、声线粗细 +0.85。1227 保留原自然度设置。"
            if native else "应用音调 +13、声线粗细 +0.85、真人自然度 75%。仅调整这三项，随当前模型保存。"
        )
        self._astra_label.setText("AstraF0（底包）" if fallback else "AstraF0")
        self._astra_label.setToolTip(
            "底包缺少当前音高算法的依赖，本次使用原生 AstraF0，保留 Studio 处理和之前的音高设置。"
            if fallback else ""
        )
        self._astra_label.setVisible(not studio or fallback)
        self.chk_linked_speech.setEnabled(editable and not native and not self.chk_singing_c.isChecked())
        for name in ("chk_auto_gain", "fx_rack_page"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(not native)
        for key in ("naturalness", "protect", "deess", "eq_high", "voice_sim", "lookahead_time"):
            for controls in (self.sliders, self.value_edits):
                if key in controls:
                    controls[key].setEnabled(not native)
        queued = not native or self._is_asio_host()
        for key in ("chk_game_mode", "chk_manual_cushion", "lbl_auto_cushion"):
            widget = getattr(self, key, None)
            if widget is not None:
                widget.setEnabled(queued)
        for controls in (self.sliders, self.value_edits):
            if "output_cushion_ms" in controls:
                controls["output_cushion_ms"].setEnabled(queued)

    def _on_f0_changed(self, method):
        self._sync_engine_picker()
        if self._engine_pref != STUDIO or not self.running or self.engine is None:
            return
        eng = self.engine
        self._enqueue_hot_task(
            lambda: eng.set_f0_method(method),
            "切换音高算法",
            "● 切换 %s…" % method.upper(),
        )

    def _flush_formant(self):
        val = self._pending_formant
        self._pending_formant = None
        if val is None or not self.running or self.engine is None:
            return
        try:
            self.engine._apply_slider("formant", val)
        except Exception:
            pass

    def _update_index_badge(self, idx_text=None, backend=None):
        badge = getattr(self, "lbl_index_badge", None)
        if badge is None:
            return
        if backend is not None:
            if backend == "gpu_fp16":
                badge.setText("GPU 索引")
                set_widget_prop(badge, "state", "on")
                badge.setToolTip("索引正在 GPU (FP16) 上实时加速检索")
            elif backend == "cpu_faiss":
                badge.setText("CPU 索引")
                set_widget_prop(badge, "state", "on")
                badge.setToolTip("索引正在 CPU (FAISS) 上实时检索")
            else:
                badge.setText("未使用")
                set_widget_prop(badge, "state", "off")
                badge.setToolTip("当前未加载特征索引")
            return
        self._last_badge_be = None
        txt = self.index_combo.currentText() if idx_text is None else idx_text
        active = txt not in ("", "（不使用索引）")
        badge.setText("已选索引" if active else "未使用")
        set_widget_prop(badge, "state", "on" if active else "off")
        badge.setToolTip("已选定索引文件（检索占比 > 0 时生效）" if active else "未选择索引文件")

    def _cancel_index_request(self):
        if self._index_request is not None:
            self._index_request.update(None)
            self._index_request = None

    def _queue_index(self, path, rate):
        self._cancel_index_request()
        self._index_request = request = _IndexRequest(path, rate if path else 0.0)
        eng = self.engine
        self._enqueue_hot_task(lambda: request.run(eng), "切换索引", "● 加载索引中…")

    def _sync_loaded_index(self):
        """启动或换模携带的占比快照可能已经过时。只校正同一模型的索引。"""
        cfg = self.engine.cfg
        if cfg.pth_path != self._abs_pth():
            return
        path = self._abs_index()
        rate = self.sliders["index_rate"].value() / 100.0 if path else 0.0
        if cfg.index_path == path and cfg.index_rate == rate:
            return
        bundle = getattr(self.engine.rvc, "_index_bundle", None)
        if rate == 0 or (bundle is not None and bundle.path == path):
            self.engine._apply_slider("index_rate", rate)
            if cfg.index_path == path:
                return
        request = self._index_request
        if request is None or request.path != path or not request.update(rate):
            self._queue_index(path, rate)

    def _on_index_changed(self, idx_text, from_model_switch=False):
        if hasattr(self, "stat_index"):
            self.stat_index.setText("关闭" if idx_text in ("", "（不使用索引）") else "已启用")
        self._update_index_badge(idx_text=idx_text)
        if not from_model_switch and not getattr(self, "_preset_guard", False):
            if self.running and self.engine is not None:
                self._queue_index(self._abs_index(), self.sliders["index_rate"].value() / 100.0)
            self._remember_preset()
            self._save_settings()

    def _pick_index_for_model(self, name):
        preset = self.model_presets.get(name) if name else None
        if isinstance(preset, dict) and "index" in preset:
            saved = str(preset.get("index") or "").strip()
            if saved in ("", "（不使用索引）"):
                return "（不使用索引）"
            cand = self._resolve_index_file(saved)
            if cand and os.path.isfile(cand):
                return saved
        return self._find_matching_index(name)

    def _on_model_changed(self, name):
        old = getattr(self, "_current_model", "")
        switched = bool(old and old != name)
        if switched:
            self._cancel_index_request()
        if switched and not self._preset_guard:
            self._capture_preset(old)
        if old != name:
            self._preset_undo = None
        self._current_model = name or ""
        need_idx_init = (not old) and hasattr(self, "index_combo") and self.index_combo.currentText() in ("", "（不使用索引）")
        if (switched or need_idx_init) and not self._preset_guard and hasattr(self, "index_combo"):
            self._set_index_combo_text(self._pick_index_for_model(name))
        if name and not self._preset_guard:
            # 运行中热切模型期间屏蔽滑块提前向旧模型下发参数/索引，待防抖后由 _run_hot_model_switch 原子生效
            if switched and self.running:
                self._switching_model_ui = True
                try:
                    self._apply_preset(name)
                finally:
                    self._switching_model_ui = False
            else:
                self._apply_preset(name)
        if hasattr(self, "lbl_hero_model"):
            disp = self._model_display_name(name)
            self.lbl_hero_model.setText(disp)
            self.lbl_hero_model.setToolTip(name or "")
        if hasattr(self, "stat_model"):
            self.stat_model.setText(name or "—")
        self._sync_model_list_selection(name)
        self._update_pin_button(name)
        self._on_index_changed(
            self.index_combo.currentText() if hasattr(self, "index_combo") else "",
            from_model_switch=True,
        )
        self._sync_mini_meta()
        if switched and self.running and self.engine is not None:
            self._formant_timer.stop()
            self._pending_formant = None
            self._hot_model_timer.start(240)

    def _page_device(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(20, 8, 20, 14)
        lay.setSpacing(14)

        f, card_lay = card("音频设备与路由", "配好后自动记住，平时无需频繁切换")
        self._routing_card = f
        self.host_combo = QComboBox()
        self.host_combo.currentIndexChanged.connect(lambda _i: self._fill_devices())
        row0 = QHBoxLayout()
        row0.setSpacing(14)
        row0.addLayout(field_row("设备类型", self.host_combo), 1)
        self.chk_wasapi = QCheckBox("独占 WASAPI 设备")
        row0.addWidget(self.chk_wasapi)
        card_lay.addLayout(row0)

        from tools import audio_backend
        asio_row = QHBoxLayout()
        self.chk_asio = QCheckBox("启用 ASIO")
        self.chk_asio.setChecked(audio_backend.ASIO_ENABLED)
        self.chk_asio.setToolTip("Windows 可选音频后端。更改后请从托盘退出并重新启动客户端。")
        self.lbl_asio = QLabel()
        self.lbl_asio.setObjectName("hint")
        self.lbl_asio.setWordWrap(True)
        self.chk_asio.toggled.connect(self._asio_preference_changed)
        asio_row.addWidget(self.chk_asio)
        asio_row.addWidget(self.lbl_asio, 1)
        if sys.platform != "win32":
            self.chk_asio.hide()
            self.lbl_asio.hide()
        card_lay.addLayout(asio_row)

        self.in_combo = QComboBox()
        self.out_combo = QComboBox()
        self.monitor_combo = QComboBox()
        for cb in (self.in_combo, self.out_combo, self.monitor_combo):
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(16)
        self.monitor_combo.setToolTip("实时监听（耳返）与主控台「试听」回放所用的耳机/音响（不经过虚拟麦、不发给队友）")
        self.monitor_combo.currentIndexChanged.connect(lambda _i: self._on_monitor_changed())
        self.chk_live_monitor = QCheckBox("实时监听")
        self.chk_live_monitor.setChecked(False)
        self.chk_live_monitor.setCursor(Qt.PointingHandCursor)
        self.chk_live_monitor.setToolTip(
            "将变声后的实时输出同步送到监听设备（耳机耳返），不影响虚拟麦进游戏；请戴耳机开启以防回声"
        )
        self.chk_live_monitor.toggled.connect(self._on_live_monitor_toggled)
        self.btn_test_mon = QPushButton("测试声音")
        self.btn_test_mon.setObjectName("ghost")
        self.btn_test_mon.setCursor(Qt.PointingHandCursor)
        self.btn_test_mon.setToolTip("向当前监听设备播放一声轻柔提示音，确认耳机能出声")
        self.btn_test_mon.clicked.connect(self._test_monitor_device)
        mon_row = QHBoxLayout()
        mon_row.setSpacing(10)
        mon_row.addLayout(field_row("监听设备", self.monitor_combo), 1)
        mon_row.addWidget(self.chk_live_monitor)
        mon_row.addWidget(self.btn_test_mon)

        self.sl_mon_vol = QSlider(Qt.Horizontal)
        self.sl_mon_vol.setRange(0, 150)
        self.sl_mon_vol.setValue(100)
        self.sl_mon_vol.setToolTip("实时监听（耳返）独立音量（0%–150%，不影响输出给队友的音量）")
        self.lbl_mon_vol = QLabel("100%")
        self.lbl_mon_vol.setObjectName("hint")
        self.lbl_mon_vol.setFixedWidth(40)
        self.lbl_mon_vol.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.sl_mon_vol.valueChanged.connect(self._on_monitor_volume_changed)
        self.sl_mon_vol.sliderReleased.connect(self._save_settings)
        mon_vol_wrap = QWidget()
        mon_vol_row = QHBoxLayout(mon_vol_wrap)
        mon_vol_row.setContentsMargins(0, 0, 0, 0)
        mon_vol_row.setSpacing(10)
        mon_vol_row.addWidget(self.sl_mon_vol, 1)
        mon_vol_row.addWidget(self.lbl_mon_vol)

        card_lay.addLayout(field_row("输入设备", self.in_combo))
        card_lay.addLayout(field_row("输出设备", self.out_combo))
        self._asio_routes = {}
        self._asio_last_device = ""
        self._asio_devices = {}
        self._before_asio = None
        self.asio_channels = QWidget()
        self.asio_channels.setObjectName("transparentBox")
        channels = QHBoxLayout(self.asio_channels)
        channels.setContentsMargins(0, 0, 0, 0)
        channels.setSpacing(14)
        self.asio_in_combo = QComboBox()
        self.asio_out_combo = QComboBox()
        self.asio_in_combo.setToolTip("选择麦克风所接的单个 ASIO 输入通道")
        self.asio_out_combo.setToolTip("选择同一驱动上的单个输出通道或相邻的两个输出通道")
        channels.addLayout(field_row("麦克风通道", self.asio_in_combo), 1)
        channels.addLayout(field_row("输出通道", self.asio_out_combo), 1)
        self.asio_channels.hide()
        card_lay.addWidget(self.asio_channels)
        self.in_combo.currentIndexChanged.connect(self._asio_device_changed)
        self.asio_in_combo.currentIndexChanged.connect(self._asio_channel_changed)
        self.asio_out_combo.currentIndexChanged.connect(self._asio_channel_changed)
        card_lay.addLayout(mon_row)
        card_lay.addLayout(field_row("监听音量", mon_vol_wrap))

        row = QHBoxLayout()
        row.setSpacing(14)
        b = QPushButton("重载设备列表")
        b.setObjectName("ghost")
        b.clicked.connect(lambda _checked=False: self.refresh_devices(scan_models=True))
        if self._modern:
            b.setStyleSheet("padding: 3px 9px; font-size: 11px;")
            b.setCursor(Qt.PointingHandCursor)
            f._head_layout.addWidget(b)
        else:
            row.addWidget(b)
        self.rb_sr_model = QRadioButton("使用模型采样率")
        self.rb_sr_dev = QRadioButton("使用设备采样率")
        self.grp_sr = QButtonGroup(self)
        self.grp_sr.addButton(self.rb_sr_model)
        self.grp_sr.addButton(self.rb_sr_dev)
        self.rb_sr_dev.setChecked(True)
        row.addWidget(self.rb_sr_model)
        row.addWidget(self.rb_sr_dev)
        self.lbl_sr = QLabel("采样率: —")
        self.lbl_sr.setObjectName("hint")
        row.addWidget(self.lbl_sr)
        row.addStretch(1)
        self.lbl_dev_restart = QLabel("设备设置已修改，重启变声后生效")
        self.lbl_dev_restart.setObjectName("amberHint")
        self.lbl_dev_restart.setVisible(False)
        row.addWidget(self.lbl_dev_restart)
        card_lay.addLayout(row)

        sr_box = QFrame()
        sr_box.setObjectName("subTile")
        srl = QHBoxLayout(sr_box)
        srl.setContentsMargins(11, 7, 10, 7)
        srl.setSpacing(8)
        self.lbl_sr_health = QLabel("采样率体检：等待检测…")
        self.lbl_sr_health.setObjectName("hint")
        self.lbl_sr_health.setWordWrap(True)
        btn_mmsys = QPushButton("系统声音面板")
        btn_mmsys.setObjectName("ghost")
        btn_mmsys.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        btn_mmsys.setCursor(Qt.PointingHandCursor)
        btn_mmsys.setToolTip("分别查看「录制」和「播放」设备的默认格式。蓝牙耳麦的录音采样率可能固定，修改后请重载设备列表。")
        btn_mmsys.clicked.connect(self._open_win_sound_panel)
        srl.addWidget(self.lbl_sr_health, 1)
        srl.addWidget(btn_mmsys)
        card_lay.addWidget(sr_box)

        for cb in (self.host_combo, self.in_combo, self.out_combo):
            cb.currentIndexChanged.connect(self._on_device_setting_changed)
        self.chk_wasapi.toggled.connect(self._on_device_setting_changed)
        self.rb_sr_model.toggled.connect(self._on_device_setting_changed)
        self.rb_sr_dev.toggled.connect(self._on_device_setting_changed)
        lay.addWidget(f)
        self._device_scroll = scroll
        if self._modern:
            # 新布局：本页只保留设备路由，快捷键 / 更新等移至「设置」页
            card_lay.addWidget(self._audition_tip_label())
            lay.addStretch(1)
            scroll.setWidget(inner)
            return scroll

        lay.addWidget(self._build_hotkey_card(modern=False))
        lay.addWidget(self._build_layout_card())
        upd_card = self._build_update_card(modern=False)
        self._update_card = upd_card
        lay.addWidget(upd_card)
        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _audition_tip_label(self):
        tlab = QLabel(
            "· 监听与试听：勾选「实时监听」即可将变声输出同步耳返到耳机，同时虚拟麦正常进游戏（请戴耳机防回声）；"
            "不想实时听延迟时也可用主控台「试听」录一段回放自检（静音态同样可用）。"
        )
        tlab.setObjectName("hint")
        tlab.setWordWrap(True)
        return tlab

    def _build_hotkey_card(self, modern=False):
        lw = 78 if modern else 64
        hk_card, hk_lay = card("全局快捷键与系统托盘", "游戏全屏时生效 · 无键盘钩子不触反作弊")
        hk_row = QHBoxLayout()
        hk_row.setSpacing(18)
        self.hk_mute = HotkeyButton(self._hotkey_specs["mute"])
        self.hk_mute.changed.connect(lambda s: self._on_hotkey_rebound("mute", s))
        self.hk_raw = HotkeyButton(self._hotkey_specs["raw"])
        self.hk_raw.changed.connect(lambda s: self._on_hotkey_rebound("raw", s))
        hk_row.addLayout(field_row("一键静音", self.hk_mute, label_w=lw))
        hk_row.addLayout(field_row("变声/原声", self.hk_raw, label_w=68))
        hk_row.addStretch(1)
        hk_lay.addLayout(hk_row)

        tray_row = QHBoxLayout()
        tray_row.setSpacing(14)
        self.rb_close_ask = QPushButton("每次询问")
        self.rb_close_tray = QPushButton("最小化到托盘")
        self.rb_close_quit = QPushButton("直接退出")
        close_grp = QButtonGroup(self)
        close_grp.setExclusive(True)
        for b in (self.rb_close_ask, self.rb_close_tray, self.rb_close_quit):
            close_grp.addButton(b)
        close_seg = make_seg_bar([self.rb_close_ask, self.rb_close_tray, self.rb_close_quit])
        self.rb_close_ask.setChecked(True)
        self.rb_close_ask.clicked.connect(lambda: self._set_close_action("ask"))
        self.rb_close_tray.clicked.connect(lambda: self._set_close_action("tray"))
        self.rb_close_quit.clicked.connect(lambda: self._set_close_action("quit"))
        self.chk_auto_start = QCheckBox("启动后自动开始变声")
        self.chk_auto_start.setChecked(False)
        tray_row.addLayout(field_row("关闭按钮", close_seg, label_w=lw))
        tray_row.addSpacing(8)
        tray_row.addWidget(self.chk_auto_start)
        tray_row.addStretch(1)
        hk_lay.addLayout(tray_row)
        if not modern:
            hk_lay.addWidget(self._audition_tip_label())
        return hk_card

    def _build_update_card(self, modern=False):
        lw = 78 if modern else 64
        upd_card, upd_lay = card("版本与自动更新", "当前 %s · 仅更新客户端模块，保留模型与配置" % APP_VERSION)
        self.chk_auto_update = QCheckBox("启动时自动检查更新")
        self.chk_auto_update.setChecked(True)
        self.chk_auto_update.toggled.connect(lambda _on: self._save_settings())
        upd_card._head_layout.addWidget(self.chk_auto_update)

        ver_row = QHBoxLayout()
        ver_row.setSpacing(8)
        self.ver_combo = QComboBox()
        self.ver_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.ver_combo.setMinimumContentsLength(14)
        self.ver_combo.addItem("%s（当前）" % APP_VERSION, APP_VERSION)
        self.ver_combo.currentIndexChanged.connect(self._on_ver_selected)
        self.btn_check_upd = QPushButton("检查更新")
        self.btn_check_upd.setObjectName("ghost")
        self.btn_check_upd.setCursor(Qt.PointingHandCursor)
        self.btn_check_upd.clicked.connect(lambda: self._start_check_updates(silent=False))
        self.btn_apply_upd = QPushButton("切换到此版本")
        self.btn_apply_upd.setObjectName("ghost")
        self.btn_apply_upd.setCursor(Qt.PointingHandCursor)
        self.btn_apply_upd.setEnabled(False)
        self.btn_apply_upd.clicked.connect(self._apply_selected_version)
        self.btn_open_rel = QPushButton("发布页")
        self.btn_open_rel.setObjectName("ghost")
        self.btn_open_rel.setCursor(Qt.PointingHandCursor)
        self.btn_open_rel.clicked.connect(self._open_releases_page)
        ver_row.addLayout(field_row("目标版本", self.ver_combo, label_w=lw), 1)
        ver_row.addWidget(self.btn_check_upd)
        ver_row.addWidget(self.btn_apply_upd)
        ver_row.addWidget(self.btn_open_rel)
        upd_lay.addLayout(ver_row)

        bak_row = QHBoxLayout()
        bak_row.setSpacing(8)
        self.backup_combo = QComboBox()
        self.backup_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.backup_combo.setMinimumContentsLength(12)
        self.btn_restore_bak = QPushButton("恢复备份")
        self.btn_restore_bak.setObjectName("ghost")
        self.btn_restore_bak.setCursor(Qt.PointingHandCursor)
        self.btn_restore_bak.setEnabled(False)
        self.btn_restore_bak.clicked.connect(self._restore_selected_backup)
        self.edit_mirror = QLineEdit()
        self.edit_mirror.setPlaceholderText("可选下载镜像，如 https://gh-proxy.com/（留空直连）")
        self.edit_mirror.setToolTip("国内直连 GitHub 缓慢时可填镜像前缀，留空自动使用系统代理直连")
        self.edit_mirror.editingFinished.connect(self._on_mirror_edited)
        bak_row.addLayout(field_row("本地备份", self.backup_combo, label_w=lw), 1)
        bak_row.addWidget(self.btn_restore_bak)
        if modern:
            upd_lay.addLayout(bak_row)
            upd_lay.addLayout(field_row("加速镜像", self.edit_mirror, label_w=lw))
        else:
            bak_row.addSpacing(6)
            bak_row.addLayout(field_row("加速镜像", self.edit_mirror, label_w=60), 1)
            upd_lay.addLayout(bak_row)

        self.lbl_upd_status = QLabel("点击「检查更新」拉取全部历史版本（支持任意升级 / 回退并自动备份）")
        self.lbl_upd_status.setObjectName("hint")
        self.lbl_upd_status.setWordWrap(True)
        upd_lay.addWidget(self.lbl_upd_status)

        self.upd_notes = QPlainTextEdit()
        self.upd_notes.setReadOnly(True)
        self.upd_notes.setMaximumHeight(92)
        self.upd_notes.setPlaceholderText("选择版本后可在此预览对应 Release 更新日志…")
        self.upd_notes.setVisible(False)
        upd_lay.addWidget(self.upd_notes)
        return upd_card

    def _build_layout_card(self):
        """界面布局切换：原布局 / 新布局（重建界面需重启客户端）。"""
        lay_card, ll = card("界面布局", "原布局保持不变 · 切换后重启客户端生效")
        self.rb_layout_classic = QPushButton("原布局")
        self.rb_layout_modern = QPushButton("新布局")
        self.rb_layout_classic.setToolTip("保持当前熟悉的四页布局")
        self.rb_layout_modern.setToolTip(
            "新增「设置」页、主控台按功能分组、电平表放大、音色修饰与效果机架联动标注"
        )
        seg = make_seg_bar([self.rb_layout_classic, self.rb_layout_modern])
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        grp.addButton(self.rb_layout_classic)
        grp.addButton(self.rb_layout_modern)
        (self.rb_layout_modern if self._layout_pref == "modern" else self.rb_layout_classic).setChecked(True)
        self.rb_layout_classic.clicked.connect(lambda: self._on_layout_pref_changed("classic"))
        self.rb_layout_modern.clicked.connect(lambda: self._on_layout_pref_changed("modern"))
        self.lbl_layout_hint = QLabel("")
        self.lbl_layout_hint.setObjectName("amberHint")
        self.lbl_layout_hint.setVisible(False)
        self.btn_layout_restart = QPushButton("立即重启")
        self.btn_layout_restart.setObjectName("ghost")
        self.btn_layout_restart.setCursor(Qt.PointingHandCursor)
        self.btn_layout_restart.setVisible(False)
        self.btn_layout_restart.clicked.connect(self._restart_for_layout)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addLayout(field_row("布局方案", seg, label_w=78 if self._modern else 64))
        row.addWidget(self.lbl_layout_hint)
        row.addStretch(1)
        row.addWidget(self.btn_layout_restart)
        ll.addLayout(row)
        return lay_card

    def _on_layout_pref_changed(self, mode):
        self._layout_pref = mode if mode in LAYOUT_MODES else "classic"
        self._save_settings()
        pending = self._layout_pref != self.layout_mode
        name = "新布局" if self._layout_pref == "modern" else "原布局"
        self.lbl_layout_hint.setText("已选择%s，重启客户端后生效" % name)
        self.lbl_layout_hint.setVisible(pending)
        self.btn_layout_restart.setVisible(pending)

    def _restart_for_layout(self):
        if self.running:
            ans = QMessageBox.question(
                self, "重启客户端", "当前正在变声，重启会短暂中断音频，确定立即重启以应用新布局吗？"
            )
            if ans != QMessageBox.Yes:
                return
        self._restart_self()

    def _page_settings(self):
        """新布局专属「设置」页：界面布局 / 快捷键与托盘 / 模型库 / 版本更新。"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(20, 8, 20, 14)
        lay.setSpacing(14)

        lay.addWidget(self._build_layout_card())
        lay.addWidget(self._build_hotkey_card(modern=True))

        lib_card, lib_lay = card("模型库", "左侧模型列表的扫描范围与显示选项")
        lib_row = QHBoxLayout()
        lib_row.setSpacing(12)
        lib_lbl = QLabel("扫描目录")
        lib_lbl.setObjectName("fieldLabel")
        lib_lbl.setFixedWidth(78)
        btn_dirs = QPushButton("管理模型文件夹…")
        btn_dirs.setObjectName("ghost")
        btn_dirs.setCursor(Qt.PointingHandCursor)
        btn_dirs.setToolTip("添加额外模型文件夹（支持多目录递归扫描与子文件夹分类）")
        btn_dirs.clicked.connect(self._manage_model_dirs)
        lib_row.addWidget(lib_lbl)
        lib_row.addWidget(btn_dirs)
        lib_row.addSpacing(8)
        self.chk_ckpt.setStyleSheet("")
        self.chk_ckpt.setToolTip("在模型列表中同时显示训练过程中保存的 G_/D_ 检查点文件")
        lib_row.addWidget(self.chk_ckpt)
        lib_row.addStretch(1)
        lib_lay.addLayout(lib_row)
        lay.addWidget(lib_card)

        upd_card = self._build_update_card(modern=True)
        self._update_card = upd_card
        self._settings_scroll = scroll
        lay.addWidget(upd_card)
        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _asio_preference_changed(self, _checked):
        self._update_asio_hint()
        self._save_settings()

    def _update_asio_hint(self):
        from tools import audio_backend as backend
        # 旧版 sounddevice 的默认 DLL 已内置 ASIO，开关无法卸载它。
        built_in = self._asio_available and not backend.ASIO_ENABLED
        fixed = (backend.ASIO_EXTERNAL or built_in) and not backend.ASIO_SAFE
        self.chk_asio.setVisible(sys.platform == "win32" and not fixed)
        if fixed:
            hint = "当前环境支持 ASIO，实际接口以「设备类型」为准" if self._asio_available else "环境已请求 ASIO，当前音频库未提供此接口"
        elif self.chk_asio.isChecked() != backend.ASIO_ENABLED:
            hint = "请从托盘退出并重启客户端，更改才会生效"
        elif backend.ASIO_SAFE:
            hint = "安全模式已暂停 ASIO，可取消勾选后正常启动"
        elif backend.ASIO_ERROR:
            hint = "ASIO 音频库加载失败，仍可使用 WASAPI 或 MME"
        elif self._asio_available:
            hint = "已加载，请在设备类型中选择 ASIO 并指定通道"
        elif backend.ASIO_ENABLED:
            hint = "未检测到 ASIO 接口，请检查驱动及整合包的 sounddevice"
        else:
            hint = "适用于带 ASIO 驱动的声卡，勾选后需退出并重启客户端"
        self.lbl_asio.setText(hint)
        self.lbl_asio.setToolTip(backend.ASIO_ERROR or hint)

    def _device_warning(self, message):
        self.lbl_sr.setText("采样率: — Hz")
        self.lbl_sr_health.setObjectName("amberHint")
        self.lbl_sr_health.setText(message)
        self.lbl_sr_health.style().unpolish(self.lbl_sr_health)
        self.lbl_sr_health.style().polish(self.lbl_sr_health)

    def refresh_devices(self, scan_models=True, reinit=True):
        if self._starting:
            return
        from tools import audio_backend as backend

        cur = self.host_combo.currentText()
        try:
            if reinit and not self.running and self.engine is not None:
                self.engine.update_devices()
            names = [api["name"] for api in backend.sd.query_hostapis()]
        except (backend.sd.PortAudioError, ValueError) as exc:
            self._device_warning("读取声卡失败，请检查系统音频服务和设备连接后重载设备列表。")
            self.append_log("读取音频设备失败：%s" % exc)
            if scan_models:
                self._fill_models()
            return False
        if backend.ASIO_SAFE:
            names = [name for name in names if name.strip().upper() != "ASIO"]
        self._asio_available = any(name.strip().upper() == "ASIO" for name in names)
        if not self._asio_available and (self._is_asio_host() or backend.ASIO_SAVED_HOST):
            # 保存的 ASIO 驱动丢失时保留空路由，避免自动启动时打开别的麦克风。
            names.append("ASIO")
        self._update_asio_hint()
        self.host_combo.blockSignals(True)
        self.host_combo.clear()
        if cur and cur not in names:
            names.append(cur)
        self.host_combo.addItems(names)
        wasapi = next((i for i in range(self.host_combo.count())
                       if "WASAPI" in self.host_combo.itemText(i).upper()), -1)
        mme = next((i for i in range(self.host_combo.count())
                    if self.host_combo.itemText(i).upper() == "MME"), -1)
        if cur:
            self.host_combo.setCurrentText(cur)
        elif wasapi >= 0:
            self.host_combo.setCurrentIndex(wasapi)
        elif mme >= 0:
            self.host_combo.setCurrentIndex(mme)
        self.host_combo.blockSignals(False)
        ok = self._fill_devices()
        if scan_models:
            self._fill_models()
        return ok

    def _is_asio_host(self):
        return self.host_combo.currentText().strip().upper() == "ASIO"

    def _asio_device_changed(self, *_args):
        if not self._is_asio_host():
            return
        name = self.in_combo.currentText()
        device = self._asio_devices.get(name)
        if device:
            self._asio_last_device = name
        # 输出设备始终跟随同一驱动，切换期间不把中间状态写入任一设备的预设。
        mic, out = self.asio_in_combo, self.asio_out_combo
        blocked = [(cb, cb.blockSignals(True)) for cb in (self.out_combo, mic, out)]
        try:
            self.out_combo.setCurrentIndex(self.in_combo.currentIndex())
            mic.clear()
            out.clear()
            self.asio_channels.setEnabled(bool(device))
            if not device:
                return
            n_in, n_out = device["max_input_channels"], device["max_output_channels"]
            saved = self._asio_routes.get(name, {})
            if not isinstance(saved, dict):
                saved = {}
            for i in range(n_in):
                mic.addItem(str(i + 1), i)
            for i in range(n_out - 1):
                out.addItem("%d / %d（立体声）" % (i + 1, i + 2), (i, True))
            for i in range(n_out):
                out.addItem("%d（单声道）" % (i + 1), (i, False))
            # 通道数可能因驱动设置发生变化。旧通道已不存在时等待用户重选。
            mic.setPlaceholderText("请重选输入通道")
            out.setPlaceholderText("请重选输出通道")
            channel = saved.get("input", 0)
            mic.setCurrentIndex(channel if type(channel) is int and 0 <= channel < n_in else -1)
            target = (saved.get("output", 0), saved.get("stereo", n_out > 1))
            selected = -1
            if type(target[0]) is int and type(target[1]) is bool:
                selected = next((i for i in range(out.count()) if out.itemData(i) == target), -1)
            out.setCurrentIndex(selected)
        finally:
            for cb, was_blocked in blocked:
                cb.blockSignals(was_blocked)
        self._schedule_save_settings()

    def _asio_channel_changed(self, *_args):
        name = self.in_combo.currentText()
        output = self.asio_out_combo.currentData()
        channel = self.asio_in_combo.currentData()
        if not self._is_asio_host() or name not in self._asio_devices:
            return
        if output is not None and channel is not None:
            self._asio_routes[name] = {"input": channel, "output": output[0], "stereo": output[1]}
            self._schedule_save_settings()
        self._on_device_setting_changed()

    def _asio_route_ready(self):
        return (self.in_combo.currentText() in self._asio_devices
                and self.in_combo.currentText() == self.out_combo.currentText()
                and self.asio_in_combo.currentIndex() >= 0 and self.asio_out_combo.currentIndex() >= 0)

    @staticmethod
    def _restore_route_item(combo, name):
        # 未连接时保留原名，保存配置和再次启动都不能悄悄改成列表第一项。
        if name and combo.findText(name) < 0:
            combo.addItem(name)
            combo.model().item(combo.count() - 1).setEnabled(False)
        if name:
            combo.setCurrentText(name)

    def _fill_devices(self):
        from tools.audio_backend import sd

        host = self.host_combo.currentText()
        same_host = getattr(self, "_listed_host", None) == host
        try:
            apis = sd.query_hostapis()
            devs = sd.query_devices()
        except sd.PortAudioError as exc:
            self._device_warning("设备列表暂时不可用，请检查驱动后重载设备列表。")
            self.append_log("查询设备失败：%s" % exc)
            return False
        self._listed_host = host
        api = next((a for a in apis if a["name"] == host), {"devices": []})
        if self._is_asio_host() and not self._asio_available:
            api = {"name": "ASIO", "devices": []}
        asio = self._is_asio_host()
        if hasattr(self, "cmb_engine"):
            self._sync_engine_picker()
        self.asio_channels.setVisible(asio)
        self.out_combo.setEnabled(not asio)
        self.out_combo.setToolTip("ASIO 输入和输出共用同一台设备" if asio else "")
        self.chk_wasapi.setVisible(not asio)
        ins, outs = [], []
        for di in api.get("devices", []):
            d = devs[di]
            if d["max_input_channels"] > 0:
                ins.append(d["name"])
            if d["max_output_channels"] > 0:
                outs.append(d["name"])

        def pick(combo, items, prefers, cur):
            if isinstance(prefers, str):
                prefers = (prefers,)
            combo.blockSignals(True)
            try:
                combo.clear()
                combo.addItems(items)
                if cur and (same_host or cur in items):
                    self._restore_route_item(combo, cur)
                else:
                    hit = None
                    for pref in prefers:
                        hit = next((n for n in items if pref in n), None)
                        if hit is not None:
                            break
                    combo.setCurrentText(hit or (items[0] if items else ""))
            finally:
                combo.blockSignals(False)

        if asio:
            if self._before_asio is None:
                self._before_asio = (self.in_combo.currentText(), self.out_combo.currentText())
            # 不能把同名的两个单向设备拼成双工设备，也不能按名称误选重复项。
            self._asio_devices = {
                devs[i]["name"]: devs[i] for i in api.get("devices", [])
                if devs[i]["max_input_channels"] > 0 and devs[i]["max_output_channels"] > 0
                and ins.count(devs[i]["name"]) == outs.count(devs[i]["name"]) == 1
            }
            names = list(self._asio_devices)
            self.in_combo.setPlaceholderText("请选择 ASIO 设备" if names else "未找到可用的双向 ASIO 设备")
            selected = self._asio_last_device or (names[0] if len(names) == 1 else "")
            for combo in (self.in_combo, self.out_combo):
                was_blocked = combo.blockSignals(True)
                combo.clear()
                combo.addItems(names)
                combo.setCurrentIndex(combo.findText(selected))
                combo.blockSignals(was_blocked)
            self._asio_device_changed()
            # 耳返单独开流，避免再次打开已占用的 ASIO 驱动。
            outs = [devs[i]["name"] for a in apis if a["name"].strip().upper() != "ASIO"
                    for i in a.get("devices", []) if devs[i]["max_output_channels"] > 0]
        else:
            self.in_combo.setPlaceholderText("")
            prev = self._before_asio or (self.in_combo.currentText(), self.out_combo.currentText())
            self._before_asio = None
            pick(self.in_combo, ins, ("麦克风", "Microphone"), prev[0])
            pick(self.out_combo, outs, ("Voicemeeter Input",), prev[1])
        if hasattr(self, "monitor_combo"):
            cur_mon = self._get_monitor_device()
            cur_out = self.out_combo.currentText()
            auto_hint = ""
            try:
                di = api.get("default_output_device", -1)
                if asio or not isinstance(di, int) or di < 0 or di >= len(devs):
                    di = sd.default.device[1]
                if isinstance(di, int) and 0 <= di < len(devs):
                    dn = devs[di]["name"]
                    if dn in outs and dn != cur_out and not any(k in dn.lower() for k in ("voicemeeter", "vb-audio", "cable", "virtual", "vaio", "虚拟")):
                        auto_hint = dn
            except Exception:
                pass
            real_items, virt_items = [], []
            seen = set()
            for n in outs:
                if n in seen or n == cur_out:
                    continue
                seen.add(n)
                low = n.lower()
                is_v = any(k in low for k in ("voicemeeter", "vb-audio", "cable", "virtual", "vaio", "虚拟", "steam streaming"))
                if is_v:
                    virt_items.append(n)
                else:
                    real_items.append(n)
            if not auto_hint and real_items:
                auto_hint = real_items[0]
            self.monitor_combo.blockSignals(True)
            self.monitor_combo.clear()
            auto_label = ("自动（默认：%s）" % auto_hint) if auto_hint else "自动（跟随系统默认）"
            self.monitor_combo.addItem(auto_label, "")
            for n in real_items:
                self.monitor_combo.addItem(n, n)
            for n in virt_items:
                self.monitor_combo.addItem("%s  · 虚拟" % n, n)
            self._set_monitor_device(cur_mon)
            self.monitor_combo.blockSignals(False)
            self._update_audition_tooltip()
        try:
            sr = int(sd.query_devices(kind="input").get("default_samplerate", 0))
        except Exception:
            sr = int(api.get("default_samplerate", 0) or 0)
        self.lbl_sr.setText("采样率: %s Hz" % (sr or "—"))
        self._update_sr_health()
        return True

    def _open_win_sound_panel(self):
        try:
            subprocess.Popen(["rundll32.exe", "shell32.dll,Control_RunDLL", "mmsys.cpl,,0"])
        except OSError as exc:
            self.append_log("无法打开系统声音面板：%s" % exc)

    def _update_sr_health(self):
        if not hasattr(self, "lbl_sr_health"):
            return
        try:
            from tools.audio_backend import sd
            apis = sd.query_hostapis()
            devs = sd.query_devices()
            host = self.host_combo.currentText()
            api = next((a for a in apis if a["name"] == host), None)
            in_name = self.in_combo.currentText()
            out_name = self.out_combo.currentText()
            in_sr = out_sr = 0
            inputs, outputs = [], []
            if api is not None:
                for di in api.get("devices", []):
                    d = devs[di]
                    if d["name"] == in_name and d.get("max_input_channels", 0) > 0:
                        inputs.append(d)
                        in_sr = int(d.get("default_samplerate", 0) or 0)
                    if d["name"] == out_name and d.get("max_output_channels", 0) > 0:
                        outputs.append(d)
                        out_sr = int(d.get("default_samplerate", 0) or 0)
            if not self._is_asio_host():
                if api is None:
                    self._device_warning("未找到音频接口「%s」，请检查声卡驱动或重新选择。" % (host or "未选择"))
                    return
                issues = []
                for role, name, matched in (("输入", in_name, inputs), ("输出", out_name, outputs)):
                    if not name:
                        issues.append("未选择%s设备" % role)
                    elif not matched:
                        issues.append("%s设备「%s」未连接" % (role, name))
                    elif len(matched) > 1:
                        issues.append("%s设备「%s」重名，请在系统中改名" % (role, name))
                if issues:
                    self._device_warning("，".join(issues) + "。请重载设备列表或重新选择。")
                    return
            if self._is_asio_host():
                self.lbl_sr.setText("采样率: %s Hz" % (in_sr or "—"))
                ready = self._asio_route_ready()
                self.lbl_sr_health.setObjectName("hint" if ready else "amberHint")
                self.lbl_sr_health.setText(
                    "输入和输出共用同一 ASIO 驱动，实际采样率由驱动决定。耳返请选择其他音频设备。"
                    if ready else "请先选择支持双向音频的 ASIO 设备和有效的输入、输出通道。"
                )
            elif in_sr > 0 and out_sr > 0:
                self.lbl_sr.setText("设备默认 %d / %d Hz" % (in_sr, out_sr))
                if in_sr != out_sr:
                    self.lbl_sr_health.setObjectName("amberHint")
                    hint = "输入默认 %d Hz，输出默认 %d Hz。" % (in_sr, out_sr)
                    if in_sr <= 16000:
                        hint += "若使用蓝牙耳麦，通话时录音端的采样率可能固定。"
                    if "WASAPI" in host:
                        hint += "启动时先查找共同采样率，必要时尝试共享模式自动转换。"
                    else:
                        hint += "启动时会查找共同采样率。若无法启动，可改用 Windows WASAPI 共享模式。"
                    self.lbl_sr_health.setText(hint)
                else:
                    self.lbl_sr_health.setObjectName("greenHint")
                    self.lbl_sr_health.setText(
                        "✓ 采样率一致，输入与输出均为 %d Hz" % in_sr
                    )
            else:
                self.lbl_sr_health.setObjectName("hint")
                self.lbl_sr_health.setText("采样率体检：请先选择有效的输入与输出设备")
            self.lbl_sr_health.style().unpolish(self.lbl_sr_health)
            self.lbl_sr_health.style().polish(self.lbl_sr_health)
        except (sd.PortAudioError, IndexError, ValueError, TypeError):
            self._device_warning("无法读取音频设备状态，请重载设备列表。")

    def _metric_tile(self, title, val="—"):
        box = QFrame()
        box.setObjectName("subTile")
        bl = QVBoxLayout(box)
        bl.setContentsMargins(12, 9, 12, 9)
        bl.setSpacing(2)
        k = QLabel(title)
        k.setObjectName("hint")
        v = QLabel(val)
        v.setObjectName("metricVal")
        bl.addWidget(k)
        bl.addWidget(v)
        return box, v

    def _page_perf(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(20, 8, 20, 14)
        lay.setSpacing(14)

        c_buf, l_buf = card("缓冲与推理" if self._modern else "缓冲与降噪")
        self._lat_presets = []
        buf_btns = []
        for label, vals, tip in (
            ("极速", (10, 4, 200, 0), "0.10s 采样 / 2.00s 上下文 / 0 ms 前瞻（最低延迟不降音质，额外推理不增加音频延迟）"),
            ("均衡", (16, 4, 200, 3), "0.16s 采样 / 2.00s 上下文 / 30 ms 前瞻（日常音质推荐）"),
            ("高音质", (25, 5, 250, 6), "0.25s 采样 / 2.50s 上下文 / 60 ms 前瞻（唱歌/直播直逼离线音质）"),
        ):
            pb = QPushButton(label)
            pb.setToolTip(tip)
            pb.clicked.connect(lambda _c=False, v=vals: self._apply_latency_preset(*v))
            buf_btns.append(pb)
            self._lat_presets.append((pb, vals))
        self.grp_lat_preset = QButtonGroup(self)
        self.grp_lat_preset.setExclusive(False)
        lat_bar = make_seg_bar(buf_btns)
        for pb in buf_btns:
            self.grp_lat_preset.addButton(pb)
        if self._modern:
            self.lbl_lat_custom = QLabel("自定义")
            self.lbl_lat_custom.setObjectName("customTag")
            self.lbl_lat_custom.setToolTip("当前缓冲参数与三档预设都不一致")
            self.lbl_lat_custom.setVisible(False)
            c_buf._head_layout.addWidget(self.lbl_lat_custom)
        c_buf._head_layout.addWidget(lat_bar)
        gb = QGridLayout()
        gb.setHorizontalSpacing(22)
        gb.setVerticalSpacing(12)
        gb.addWidget(self.slider_tile("block_time", "采样长度", 2, 150, 25, lambda v: "%.2f" % (v / 100), " s"), 0, 0)
        gb.addWidget(self.slider_tile("crossfade_length", "淡入淡出", 1, 15, 5, lambda v: "%.2f" % (v / 100), " s"), 0, 1)
        gb.addWidget(self.slider_tile("extra_time", "额外推理", 5, 500, 250, lambda v: "%.2f" % (v / 100), " s"), 1, 0)
        t_la = self.slider_tile("lookahead_time", "前瞻上下文 (音质)", 0, 10, 4, lambda v: str(v * 10), " ms")
        t_la.setToolTip("右边界前瞻上下文：0 ms 最低延迟，30–60 ms 让 HuBERT/RMVPE/HiFiGAN 获得完整未来语境，显著提升咬字与连贯度")
        gb.addWidget(t_la, 1, 1)

        self.chk_game_mode = QCheckBox("游戏模式")
        self.chk_game_mode.setToolTip(
            "Windows + CUDA 下尝试提高 RVC 进程的 GPU 调度优先级，停止音频后恢复。\n"
            "自动输出缓冲从 120 ms 起，适合游戏抢占显卡时使用。会增加延迟，可能影响游戏帧率。"
        )
        game = QVBoxLayout()
        game.setSpacing(4)
        game.addWidget(self.chk_game_mode, 0, Qt.AlignLeft)
        tip = QLabel("显卡繁忙时优先处理语音，减少断音")
        tip.setObjectName("helper")
        tip.setWordWrap(True)
        tip.setMinimumHeight(26)
        game.addWidget(tip)
        gb.addLayout(game, 2, 0)
        self.chk_manual_cushion = QCheckBox("手动输出缓冲")
        self.chk_manual_cushion.setToolTip(
            "勾选后按指定毫秒数固定输出余量，优先于游戏模式的自动缓冲。建议先试 100 ms。\n"
            "通常至少保留 30 ms，长历史清唱至少 50 ms。ASIO 驱动余量另外计算。数值越大，延迟越高。"
        )
        reserve = self.slider_tile("output_cushion_ms", self.chk_manual_cushion, 20, 200, 100, str, " ms")
        self.lbl_auto_cushion = QLabel()
        self.lbl_auto_cushion.setObjectName("helper")
        self.lbl_auto_cushion.setMinimumHeight(26)
        reserve.layout().addWidget(self.lbl_auto_cushion)
        gb.addWidget(reserve, 2, 1)
        self._sync_output_cushion()
        self.chk_game_mode.toggled.connect(self._on_output_mode_changed)
        self.chk_manual_cushion.toggled.connect(self._on_output_mode_changed)
        l_buf.addLayout(gb)

        self.lbl_restart = QLabel("缓冲参数已修改，重启音频后生效")
        self.lbl_restart.setObjectName("amberHint")
        self.lbl_restart.setVisible(False)
        if not self._modern:
            self._make_nr_checkboxes()
            nr_row = QHBoxLayout()
            nr_row.setSpacing(18)
            nr_row.addWidget(self.chk_in_nr)
            nr_row.addWidget(self.chk_out_nr)
            nr_row.addStretch(1)
            nr_row.addWidget(self.lbl_restart)
            l_buf.addLayout(nr_row)

        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(10)
        lbl_gpu = QLabel("推理显卡")
        lbl_gpu.setObjectName("fieldLabel")
        self.gpu_combo = QComboBox()
        self.gpu_combo.setMinimumWidth(300)
        self.gpu_combo.addItem("自动选择（默认最佳显卡）", "auto")
        self.gpu_combo.setToolTip("多显卡/双显卡可指定副卡进行 RVC 推理，减轻主显卡游戏负载；切换后重启音频生效")
        self.gpu_combo.currentIndexChanged.connect(self._on_infer_device_changed)
        lbl_gpu_tip = QLabel("双显卡可指定副卡推理 · 自动适配 CUDA Graph 与 FP32")
        lbl_gpu_tip.setObjectName("helper")
        lbl_gpu_tip.setWordWrap(True)
        gpu_row.addWidget(lbl_gpu)
        gpu_row.addWidget(self.gpu_combo, 1)
        if self._modern:
            self.gpu_combo.setToolTip(self.gpu_combo.toolTip() + "\n" + lbl_gpu_tip.text())
            lbl_gpu.setFixedWidth(78)
        else:
            gpu_row.addWidget(lbl_gpu_tip)
        l_buf.addLayout(gpu_row)

        prec_row = QHBoxLayout()
        prec_row.setSpacing(10)
        lbl_prec = QLabel("推理精度")
        lbl_prec.setObjectName("fieldLabel")
        self.precision_combo = QComboBox()
        self.precision_combo.setMinimumWidth(300)
        self.precision_combo.addItem("自动（推荐：显存 ≥ 6 GB 全 FP32）", "auto")
        self.precision_combo.addItem("FP16（低占用 / 省显存，不支持则自动回退）", "fp16")
        self.precision_combo.addItem("FP32（最高精度，全链路单精度）", "fp32")
        self.precision_combo.setToolTip("可手动切换 FP16 / FP32 推理精度以平衡画质与显卡占用；切换后重启音频生效")
        self.precision_combo.currentIndexChanged.connect(self._on_precision_changed)
        lbl_prec_tip = QLabel("FP16 可明显降低显卡占用与显存 · 16系/CPU 自动回退 FP32")
        lbl_prec_tip.setObjectName("helper")
        lbl_prec_tip.setWordWrap(True)
        prec_row.addWidget(lbl_prec)
        prec_row.addWidget(self.precision_combo, 1)
        if self._modern:
            self.precision_combo.setToolTip(self.precision_combo.toolTip() + "\n" + lbl_prec_tip.text())
            lbl_prec.setFixedWidth(78)
        else:
            prec_row.addWidget(lbl_prec_tip)
        l_buf.addLayout(prec_row)

        cg_row = QHBoxLayout()
        cg_row.setSpacing(10)
        self.chk_cuda_graph = QCheckBox("启用 CUDA Graph 加速")
        self.chk_cuda_graph.setChecked(bool(getattr(self, "_cuda_graph_pref", True)))
        self.chk_cuda_graph.setToolTip(
            "开启可进一步压低推理抖动；如在游戏/OBS 并发时遇到显卡 TDR 黑屏或 CUDA 错误，请关闭此项（崩溃后会自动关闭）"
        )
        self.chk_cuda_graph.toggled.connect(self._on_cuda_graph_toggled)
        lbl_cg_tip = QLabel("如遇显卡黑屏 / TDR 复位可关闭（发生 CUDA 崩溃后会自动关闭）")
        lbl_cg_tip.setObjectName("helper")
        lbl_cg_tip.setWordWrap(True)
        cg_row.addWidget(self.chk_cuda_graph)
        if not self._modern:
            cg_row.addWidget(lbl_cg_tip)
        cg_row.addStretch(1)
        l_buf.addLayout(cg_row)
        if self._modern:
            l_buf.addWidget(self.lbl_restart)
        lay.addWidget(c_buf)

        c_stat, l_stat = card("实时性能指标")

        mg = QGridLayout()
        mg.setHorizontalSpacing(10)
        mg.setVerticalSpacing(10)
        specs = [
            ("stat_delay", "算法延迟", "0 ms"),
            ("stat_infer", "推理耗时", "0 ms"),
            ("stat_cb_avg", "处理平均", "—"),
            ("stat_cb_p95", "处理 P95", "—"),
            ("stat_cb_p99", "处理 P99", "—"),
            ("stat_overrun", "溢出 / 欠载", "0 / 0"),
            ("stat_sr", "当前采样率", "— Hz"),
            ("stat_precision", "声码器精度", "—") if self._modern else ("stat_index", "索引状态", "关闭"),
        ]
        for idx, (attr, title, init_v) in enumerate(specs):
            tile, vlab = self._metric_tile(title, init_v)
            setattr(self, attr, vlab)
            mg.addWidget(tile, idx // 4, idx % 4)
        l_stat.addLayout(mg)
        self.lbl_output_status = QLabel()
        self.lbl_output_status.setObjectName("helper")
        self.lbl_output_status.setWordWrap(True)
        self.lbl_output_status.hide()
        l_stat.addWidget(self.lbl_output_status)
        lay.addWidget(c_stat)

        c_log, l_log = card("运行日志")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setMinimumHeight(130)
        l_log.addWidget(self.log_view)
        lay.addWidget(c_log, 1)
        scroll.setWidget(inner)
        return scroll

    def slider_tile(self, key, label, lo, hi, val, fmt, suffix="", bipolar=False):
        box = QWidget()
        box.setObjectName("transparentBox")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        if isinstance(label, str):
            lab = QLabel(label)
            lab.setObjectName("fieldLabel")
        else:
            lab = label
        s = DesignSlider(lo, hi, val, bipolar=bipolar, flush=getattr(self, "_modern", False))
        s.valueChanged.connect(lambda v, k=key: self._on_slider(k, v))
        value = QLineEdit(fmt(val) + suffix)
        value.setObjectName("valueEdit")
        value.setFixedWidth(64)
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value.setFrame(False)
        s.valueChanged.connect(lambda v, lv=value, f=fmt, sf=suffix: lv.setText(f(v) + sf))

        def _apply_text(k=key, sl=s, f=fmt, sf=suffix, lo=lo, hi=hi):
            txt = value.text().replace(sf, "")
            m = re.search(r"[-+]?\d*\.?\d+", txt)
            if not m:
                value.setText(f(sl.value()) + sf)
                return
            num = float(m.group())
            scale = {"formant": 100.0, "index_rate": 100.0, "rms_mix_rate": 100.0,
                     "protect": 100.0, "deess": 100.0, "block_time": 100.0,
                     "crossfade_length": 100.0, "extra_time": 100.0,
                     "lookahead_time": 0.1}.get(k, 1.0)
            raw = max(lo, min(hi, int(round(num * scale))))
            if raw != sl.value():
                sl.setValue(raw)
            value.setText(f(sl.value()) + sf)

        value.editingFinished.connect(_apply_text)
        self.sliders[key] = s
        self.value_edits[key] = value
        top.addWidget(lab)
        top.addStretch(1)
        top.addWidget(value)
        lay.addLayout(top)
        lay.addWidget(s)
        return box

    def _page_studio(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setMinimumWidth(0)
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(20, 8, 20, 14)
        lay.setSpacing(14)

        # 1) Hero 状态与实时输出波形条
        hero = QFrame()
        hero.setObjectName("card")
        hl = QVBoxLayout(hero)
        hl.setContentsMargins(18, 14, 18, 14)
        hl.setSpacing(10)

        h_top = QHBoxLayout()
        h_top.setSpacing(10)
        info = QVBoxLayout()
        info.setSpacing(3)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        self.lbl_hero_model = ElidedLabel("未选择模型")
        self.lbl_hero_model.setObjectName("heroModel")
        self.chip_status = QLabel("● 待机")
        self.chip_status.setObjectName("statusPill")
        set_widget_prop(self.chip_status, "state", "standby")
        self.lbl_hero_ptt = QLabel("○ 待机" if self._modern else "○ 可松麦")
        self.lbl_hero_ptt.setObjectName("statusPill")
        if self._modern:
            self.lbl_hero_ptt.setToolTip("输出状态：变声尾音播完后显示「可松开按键」，按键说话（PTT）时可放心松手")
            self.lbl_hero_ptt.setVisible(False)
        set_widget_prop(self.lbl_hero_ptt, "state", "standby")
        title_row.addWidget(self.lbl_hero_model)
        title_row.addWidget(self.chip_status)
        title_row.addStretch(1)
        self.lbl_preset = ElidedLabel("按模型自动保存")
        self.lbl_preset.setObjectName("sectionHint")
        info.addLayout(title_row)
        detail_row = QHBoxLayout()
        detail_row.setSpacing(8)
        detail_row.addWidget(self.lbl_preset)
        detail_row.addWidget(self.lbl_hero_ptt)
        detail_row.addStretch(1)
        info.addLayout(detail_row)
        h_top.addLayout(info, 2)

        self.btn_presets = QPushButton("预设 ▾")
        self.btn_presets.setObjectName("auditionBtn")
        self.btn_presets.setAccessibleName("声线预设")
        self.btn_presets.setCursor(Qt.PointingHandCursor)
        self.btn_presets.setToolTip("选择名称直接应用，或将当前声线另存为跨模型预设")
        self.btn_presets.clicked.connect(self._show_named_preset_menu)
        h_top.addWidget(self.btn_presets)

        self.hero_wave_pill = SmoothWavePill(height=38)
        # 小窗口优先给模型名和运行状态留空间。
        self.hero_wave_pill.setMinimumWidth(96)
        self.hero_wave_pill.setMaximumWidth(185)
        if self._modern:
            self.hero_wave_pill.placeholder = "未开始变声"
        h_top.addWidget(self.hero_wave_pill, 1)

        self.rb_vc = QPushButton("变声")
        self.rb_monitor = QPushButton("原声")
        self.rb_vc.setToolTip("输出 RVC 变声效果")
        self.rb_monitor.setToolTip("直通原声不经模型（可用全局热键秒切）")
        route_bar = make_seg_bar((self.rb_vc, self.rb_monitor))
        self.grp_route = QButtonGroup(self)
        self.grp_route.setExclusive(True)
        self.grp_route.addButton(self.rb_vc)
        self.grp_route.addButton(self.rb_monitor)
        self.rb_vc.setChecked(True)
        self.rb_monitor.toggled.connect(lambda on: self._set_function("im") if on else None)
        self.rb_vc.toggled.connect(lambda on: self._set_function("vc") if on else None)
        h_top.addWidget(route_bar)
        hl.addLayout(h_top)

        h_idx = QHBoxLayout()
        h_idx.setSpacing(7)
        idx_lab = QLabel("索引")
        idx_lab.setObjectName("sectionHint")
        self.index_combo = QComboBox()
        self.index_combo.setEditable(True)
        self.index_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.index_combo.setMinimumContentsLength(8)
        self.index_combo.setMinimumWidth(0)
        self.index_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.index_combo.currentTextChanged.connect(self._on_index_changed)
        btn_idx = QPushButton("浏览")
        btn_idx.setObjectName("ghost")
        btn_idx.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_idx.clicked.connect(self._browse_index)
        self.btn_mute = QPushButton("静音")
        self.btn_mute.setObjectName("muteBtn")
        self.btn_mute.setCursor(Qt.PointingHandCursor)
        self.btn_mute.setToolTip("一键静音 / 解除静音（支持全局热键）")
        self.btn_mute.clicked.connect(self._toggle_mute)
        self.btn_live_mon = QPushButton("监听")
        self.btn_live_mon.setObjectName("auditionBtn")
        self.btn_live_mon.setCheckable(True)
        self.btn_live_mon.setCursor(Qt.PointingHandCursor)
        self.btn_live_mon.setToolTip("左键开关实时监听（耳机耳返，不影响虚拟麦）· 右键快速切换监听设备")
        self.btn_live_mon.setContextMenuPolicy(Qt.CustomContextMenu)
        self.btn_live_mon.customContextMenuRequested.connect(
            lambda pos: self._show_audition_menu(pos, anchor=self.btn_live_mon)
        )
        self.btn_live_mon.toggled.connect(self._on_live_monitor_toggled)
        self.btn_audition = QPushButton("试听")
        self.btn_audition.setObjectName("auditionBtn")
        self.btn_audition.setCursor(Qt.PointingHandCursor)
        self.btn_audition.setToolTip("左键试听回放（静音也可自检）· 右键快速切换监听设备")
        self.btn_audition.setContextMenuPolicy(Qt.CustomContextMenu)
        self.btn_audition.customContextMenuRequested.connect(self._show_audition_menu)
        self.btn_audition.clicked.connect(self._toggle_audition)
        self.btn_calibrate = QPushButton("✦ 校准")
        self.btn_calibrate.setObjectName("calibBtn")
        self.btn_calibrate.setCursor(Qt.PointingHandCursor)
        self.btn_calibrate.setToolTip("一键声线智能校准：录 6 秒干声（切模型自动复用），可选拖入模型原声，秒算推荐参数并 3 档试听")
        self.btn_calibrate.clicked.connect(self._open_calibration)
        self.btn_offline = QPushButton("离线")
        self.btn_offline.setObjectName("auditionBtn")
        self.btn_offline.setCursor(Qt.PointingHandCursor)
        self.btn_offline.setToolTip("离线高音质变声：拖入音频/清唱文件，使用当前模型与参数一键渲染 WAV 并试听")
        self.btn_offline.clicked.connect(self._open_offline_convert)
        self.chk_scope = QCheckBox("详细波形")
        self.chk_scope.setStyleSheet("font-size: 11px;")
        self.chk_scope.toggled.connect(self._on_scope_toggled)
        h_idx.addWidget(idx_lab)
        h_idx.addWidget(self.index_combo, 1)
        if self._modern:
            # 新布局：索引状态胶囊紧邻索引下拉框；静音归入顶部监听控制；校准/离线收进「工具 ▾」菜单
            self.lbl_index_badge = QLabel("未使用")
            self.lbl_index_badge.setObjectName("indexPill")
            set_widget_prop(self.lbl_index_badge, "state", "off")
            self.lbl_index_badge.setToolTip("当前索引状态（检索占比 > 0 时生效）")
            h_idx.addWidget(self.lbl_index_badge)
            h_idx.addWidget(btn_idx)
            self.btn_mute.setMinimumHeight(30)
            h_top.insertWidget(h_top.indexOf(route_bar), self.btn_mute)
            idx_lab.setToolTip("特征检索索引（.index），检索占比 > 0 时生效")
            vsep = QFrame()
            vsep.setObjectName("divider")
            vsep.setFixedSize(1, 18)
            h_idx.addSpacing(4)
            h_idx.addWidget(vsep)
            h_idx.addSpacing(4)
            h_idx.addWidget(self.btn_live_mon)
            h_idx.addWidget(self.btn_audition)
            self.btn_tools = QPushButton("工具…")
            self.btn_tools.setObjectName("auditionBtn")
            self.btn_tools.setCursor(Qt.PointingHandCursor)
            self.btn_tools.setToolTip("声线智能校准、离线高音质变声")
            self.btn_tools.clicked.connect(self._show_tools_menu)
            h_idx.addWidget(self.btn_tools)
            h_idx.addSpacing(4)
            h_idx.addWidget(self.chk_scope)
        else:
            h_idx.addWidget(btn_idx)
            h_idx.addWidget(self.btn_mute)
            h_idx.addWidget(self.btn_live_mon)
            h_idx.addWidget(self.btn_audition)
            h_idx.addWidget(self.btn_calibrate)
            h_idx.addWidget(self.btn_offline)
            h_idx.addSpacing(4)
            h_idx.addWidget(self.chk_scope)
        hl.addLayout(h_idx)

        self.wave_panel = QWidget()
        self.wave_panel.setVisible(False)
        wp = QHBoxLayout(self.wave_panel)
        wp.setContentsMargins(0, 4, 0, 0)
        wp.setSpacing(12)
        self.wave_out = WaveformWidget("INK")
        self.wave_in = WaveformWidget("GREEN")
        for wt, wd in (("输出波形", self.wave_out), ("输入波形", self.wave_in)):
            wb = QFrame()
            wb.setObjectName("subTile")
            wbl = QVBoxLayout(wb)
            wbl.setContentsMargins(8, 5, 8, 6)
            wbl.setSpacing(2)
            wl = QLabel(wt)
            wl.setObjectName("hint")
            wbl.addWidget(wl)
            wbl.addWidget(wd, 1)
            wp.addWidget(wb, 1)
        hl.addWidget(self.wave_panel)
        lay.addWidget(hero)

        # 2) 核心声线 2x2 + 音高算法切换
        c1, l1 = card("核心声线")
        self.rb_pm = QPushButton("PM")
        self.rb_rmvpe = QPushButton("RMVPE")
        self.rb_fcpe = QPushButton("FCPE")
        f0_bar = make_seg_bar((self.rb_pm, self.rb_rmvpe, self.rb_fcpe))
        self.grp_f0 = QButtonGroup(self)
        self.grp_f0.setExclusive(True)
        for rb in (self.rb_pm, self.rb_rmvpe, self.rb_fcpe):
            self.grp_f0.addButton(rb)
        self.rb_rmvpe.setChecked(True)
        self.rb_pm.toggled.connect(lambda on: self._on_f0_changed("pm") if on else None)
        self.rb_rmvpe.toggled.connect(lambda on: self._on_f0_changed("rmvpe") if on else None)
        self.rb_fcpe.toggled.connect(lambda on: self._on_f0_changed("fcpe") if on else None)
        dialogue = QPushButton("女声对话")
        dialogue.setObjectName("ghost")
        dialogue.setToolTip("应用音调 +13、声线粗细 +0.85、真人自然度 75%。仅调整这三项，随当前模型保存。")
        dialogue.clicked.connect(self._apply_dialogue_preset)
        self.chk_clarity = QCheckBox("清晰咬字 B")
        self.chk_clarity.setToolTip(
            "减轻低中频闷感，随当前模型保存。48 kHz 下关闭输入降噪且已有缓冲足够时，"
            "会补入少量麦克风高频辅音，可能带入环境声。其他设置下仅调整均衡。"
        )
        self.chk_clarity.toggled.connect(self._on_clarity_toggled)
        self.chk_singing_c = QCheckBox("清唱 C")
        self.chk_singing_c.setObjectName("singingC")
        self.chk_singing_c.setToolTip(
            "仅用于实时变声，请先停止变声再切换。\n"
            "CUDA 显存至少 6 GB 且采样长度至少 80 ms 时，使用至少 4 秒历史。\n"
            "只利用已收到的声音，不增加前瞻，显卡负担略增。\n"
            "响度融合临时设为 100%，跳过清晰咬字 B、自动增益和原效果机架。\n"
            "轻度去齿音、柔化高频，不加混响。沿用当前模型、音调和降噪设置。\n"
            "仅本次会话有效，不写入预设或模型配置。重启客户端后默认关闭。"
        )
        # 保留已有预设及信号绑定，隐藏两项旧控件，不占用标题栏布局。
        for option in (self.chk_clarity, self.chk_singing_c):
            option.setParent(c1)
            option.hide()
        c1._head_layout.addWidget(dialogue)
        self.cmb_engine = QComboBox()
        self.cmb_engine.setAccessibleName("实时引擎")
        for key, label in CHOICES:
            self.cmb_engine.addItem(label, key)
        self.cmb_engine.setMinimumContentsLength(8)
        self.cmb_engine.setToolTip(
            "停止变声后切换实时引擎，不改变模型和已有参数。\n"
            "Studio 原版 · 可选 PM / RMVPE / FCPE。\n"
            "融合版 · AstraF0 音高 + Studio 处理链。\n"
            "RVC 1227 · AstraF0 + 1227 推理、降噪和拼接，跳过 Studio 效果机架。\n"
            "此选项只影响实时变声。"
        )
        self._studio_pitches = available_studio_pitch(RVC_DIR)
        self._engine_pref = STUDIO
        self._dialogue_button = dialogue
        self._pitch_bar = f0_bar
        self._astra_label = QLabel("AstraF0")
        self._astra_label.setObjectName("fieldLabel")
        self._astra_label.hide()
        c1._head_layout.addWidget(QLabel("引擎"))
        c1._head_layout.addWidget(self.cmb_engine)
        c1._head_layout.addWidget(f0_bar)
        c1._head_layout.addWidget(self._astra_label)
        self.cmb_engine.currentIndexChanged.connect(self._on_engine_changed)
        self.lbl_singing_c = QLabel("清唱 C 使用 100% 响度融合，暂不使用咬字 B、自动增益和原机架。")
        self.lbl_singing_c.setObjectName("fieldLabel")
        self.lbl_singing_c.setWordWrap(True)
        self.lbl_singing_c.hide()
        l1.addWidget(self.lbl_singing_c)
        self.chk_singing_c.toggled.connect(self._on_singing_c_toggled)

        g1 = QGridLayout()
        g1.setHorizontalSpacing(22)
        g1.setVerticalSpacing(14)
        md = self._modern
        g1.addWidget(self.slider_tile("pitch", "音调" if md else "音调 (Pitch)", -24, 24, 13, lambda v: "%+d" % v, " st", True), 0, 0, 1, 2)
        g1.addWidget(self.slider_tile("formant", "声线粗细" if md else "声线粗细 (Formant)", -600, 600, 10, lambda v: "%+.2f" % (v / 100), "", True), 0, 2, 1, 2)
        t_nat = self.slider_tile("naturalness", "真人自然度", 0, 100, 35, lambda v: "%d%%" % v)
        t_nat.setToolTip(
            "调整低频、语调和呼吸动态。日常对话中，0–40% 逐步加强弱起音保护和接缝高频补偿，"
            "保留轻声和咬字动态。大幅升调时，超过 50% 会继续增强原有重音起伏。不增加前瞻。"
        )
        g1.addWidget(t_nat, 0, 4, 1, 2)
        g1.addWidget(self.slider_tile("index_rate", "检索占比" if md else "检索占比 (Index)", 0, 100, 0, lambda v: "%.2f" % (v / 100)), 1, 0, 1, 2)
        g1.addWidget(self.slider_tile("rms_mix_rate", "响度融合" if md else "响度融合 (RMS)", 0, 100, 26, lambda v: "%.2f" % (v / 100)), 1, 2, 1, 2)
        t_prot = self.slider_tile("protect", "清音保护" if md else "清音保护 (Protect)", 0, 50, 33, lambda v: "%.2f" % (v / 100))
        t_prot.setToolTip("离线同源清辅音/气口保护：开索引检索时保护 s/sh/f/t/k 与呼吸声不发糊，0.33 为推荐值，0.50 关闭")
        g1.addWidget(t_prot, 1, 4, 1, 2)
        l1.addLayout(g1)

        linked_row = QHBoxLayout()
        linked_row.setSpacing(12)
        self.chk_linked_speech = QCheckBox("连读增强（实验）")
        self.chk_linked_speech.setToolTip(
            "停止变声后切换。用于带音高的 v2 模型，需开启真人自然度。\n"
            "仅调整实时对话的内容特征，不改变音调、前瞻和输出缓冲。\n"
            "支持 CPU 和 CUDA。仅处理实时对话，原声、离线转换和独立内容编码器保持原样。"
        )
        self.chk_linked_speech.toggled.connect(self._schedule_save_settings)
        linked_row.addWidget(self.chk_linked_speech)
        linked_hint = QLabel("用于快速连读，部分音色可能读错字。停止变声后可切换。")
        linked_hint.setObjectName("sectionHint")
        linked_hint.setWordWrap(True)
        linked_row.addWidget(linked_hint, 1)
        l1.addLayout(linked_row)
        lay.addWidget(c1)

        if self._modern:
            self._build_modern_level_cards(lay)
            lay.addStretch(1)
            scroll.setWidget(inner)
            return scroll

        # 3) 声音修饰与电平 2x3 + 智能稳声 + IN/OUT 电平条
        c2, l2 = card("声音修饰与电平")
        self.chk_auto_gain = QCheckBox("智能稳声")
        self.chk_auto_gain.setChecked(True)
        self.chk_auto_gain.setStyleSheet("font-size: 11px;")
        self.chk_auto_gain.setToolTip("自动稳住说话电平 + RMVPE 置信度防半频塌陷 + 句尾持续气口柔化")
        self.chk_auto_gain.toggled.connect(self._on_auto_gain_toggled)
        c2._head_layout.addWidget(self.chk_auto_gain)
        c2._head_layout.addSpacing(10)
        self.bar_in = LevelMeterBar(color_key="MET_IN", height=6)
        self.bar_in.setFixedWidth(74)
        self.bar_out = LevelMeterBar(color_key="GREEN", height=6)
        self.bar_out.setFixedWidth(74)
        for lbl, bar in (("IN", self.bar_in), ("OUT", self.bar_out)):
            ml = QLabel(lbl)
            ml.setObjectName("sectionHint")
            c2._head_layout.addWidget(ml)
            c2._head_layout.addWidget(bar)
            c2._head_layout.addSpacing(4)

        g2 = QGridLayout()
        g2.setHorizontalSpacing(24)
        g2.setVerticalSpacing(14)
        g2.addWidget(self.slider_tile("threhold", "响应阈值 (平滑门限)", -60, 0, -60, lambda v: str(v), " dB"), 0, 0)
        g2.addWidget(self.slider_tile("input_gain", "输入增益", 0, 300, 100, lambda v: "%d%%" % v), 0, 1)
        g2.addWidget(self.slider_tile("output_gain", "输出音量", 0, 300, 100, lambda v: "%d%%" % v), 0, 2)
        g2.addWidget(self.slider_tile("deess", "齿音抑制", 0, 100, 30, lambda v: "%.2f" % (v / 100)), 1, 0)
        g2.addWidget(self.slider_tile("eq_high", "高音衰减 EQ", 0, 12, 0, lambda v: "%d" % v, " dB"), 1, 1)
        g2.addWidget(self.slider_tile("voice_sim", "语音听感", 0, 100, 0, lambda v: "%d%%" % v), 1, 2)
        l2.addLayout(g2)
        lay.addWidget(c2)

        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _show_tools_menu(self):
        menu = _style_popup_menu(QMenu(self))
        a_cal = menu.addAction("✦  声线智能校准…")
        a_cal.triggered.connect(self._open_calibration)
        a_off = menu.addAction("离线高音质变声…")
        a_off.triggered.connect(self._open_offline_convert)
        pos = self.btn_tools.mapToGlobal(QPoint(0, self.btn_tools.height() + 4))
        menu.exec(pos)

    def _make_nr_checkboxes(self):
        self.chk_in_nr = QCheckBox("输入 AI 降噪 (GTCRN)")
        self.chk_in_nr.setToolTip(
            "16 kHz 因果轻量 AI 降噪（~32 dB 底噪抑制、无水声伪影；运行中实时热生效，权重缺失时回退 TorchGate）"
        )
        self.chk_out_nr = QCheckBox("输出降噪 (TorchGate)")
        self.chk_out_nr.setToolTip("后级频谱门限降噪（运行中实时热生效）")
        self.chk_in_nr.toggled.connect(lambda on: self._on_nr_toggled(in_nr=on))
        self.chk_out_nr.toggled.connect(lambda on: self._on_nr_toggled(out_nr=on))

    def _jump_to_fx_module(self, mid=None, category=None):
        self._switch_page(1)
        fp = getattr(self, "fx_rack_page", None)
        if fp is None:
            return
        if mid and hasattr(fp, "focus_module"):
            fp.focus_module(mid, fallback_cat=category)

    def _build_modern_level_cards(self, lay):
        """新布局：电平/降噪 与 音色修饰 拆成两张卡；电平表放大，降噪控件集中于此。"""
        c2, l2 = card("电平与降噪")
        l2.setSpacing(10)
        self.chk_auto_gain = QCheckBox("智能稳声")
        self.chk_auto_gain.setChecked(True)
        self.chk_auto_gain.setStyleSheet("font-size: 11px;")
        self.chk_auto_gain.setToolTip("自动稳住说话电平 + RMVPE 置信度防半频塌陷 + 句尾持续气口柔化")
        self.chk_auto_gain.toggled.connect(self._on_auto_gain_toggled)
        c2._head_layout.addWidget(self.chk_auto_gain)

        meter_row = QHBoxLayout()
        meter_row.setSpacing(8)
        self.bar_in = LevelMeterBar(color_key="MET_IN", height=8)
        self.bar_out = LevelMeterBar(color_key="GREEN", height=8)
        for i, (tag, bar) in enumerate((("输入", self.bar_in), ("输出", self.bar_out))):
            if i:
                meter_row.addSpacing(18)
            tl = QLabel(tag)
            tl.setObjectName("meterTag")
            meter_row.addWidget(tl)
            meter_row.addWidget(bar, 1)
        meter_row.addSpacing(16)
        head = c2._head_layout
        head.insertSpacing(1, 22)
        head.insertLayout(2, meter_row, 1)
        head.setStretch(3, 0)

        g2 = QGridLayout()
        g2.setHorizontalSpacing(24)
        g2.setVerticalSpacing(12)
        t_thr = self.slider_tile("threhold", "响应阈值", -60, 0, -60, lambda v: str(v), " dB")
        t_thr.setToolTip("平滑门限：低于此电平的输入视为静音（-60 dB 基本不拦截）")
        g2.addWidget(t_thr, 0, 0)
        g2.addWidget(self.slider_tile("input_gain", "输入增益", 0, 300, 100, lambda v: "%d%%" % v), 0, 1)
        g2.addWidget(self.slider_tile("output_gain", "输出音量", 0, 300, 100, lambda v: "%d%%" % v), 0, 2)
        l2.addLayout(g2)

        self._make_nr_checkboxes()
        self.chk_in_nr.setStyleSheet("font-size: 11px;")
        self.chk_out_nr.setStyleSheet("font-size: 11px;")
        nr_row = QHBoxLayout()
        nr_row.setSpacing(16)
        nr_row.addWidget(self.chk_in_nr)
        nr_row.addWidget(self.chk_out_nr)
        nr_row.addStretch(1)
        gate_link = QPushButton("智能噪声门 (机架) →")
        gate_link.setObjectName("linkBtn")
        gate_link.setCursor(Qt.PointingHandCursor)
        gate_link.setToolTip("前往效果机架查看或挂载「智能噪声门」")
        gate_link.clicked.connect(lambda: self._jump_to_fx_module("gate", "dynamics"))
        nr_row.addWidget(gate_link)
        l2.addLayout(nr_row)
        lay.addWidget(c2)

        c3, l3 = card("音色修饰")
        hint = QLabel("与效果机架同名模块双向同步")
        hint.setObjectName("sectionHint")
        link = QPushButton("在效果机架中调整 →")
        link.setObjectName("linkBtn")
        link.setCursor(Qt.PointingHandCursor)
        link.clicked.connect(lambda: self._jump_to_fx_module("deesser", "tone"))
        c3._head_layout.addWidget(hint)
        c3._head_layout.addWidget(link)
        g3 = QGridLayout()
        g3.setHorizontalSpacing(24)
        g3.setVerticalSpacing(14)
        g3.addWidget(self.slider_tile("deess", "齿音抑制", 0, 100, 30, lambda v: "%.2f" % (v / 100)), 0, 0)
        g3.addWidget(self.slider_tile("eq_high", "高音衰减 EQ", 0, 12, 0, lambda v: "%d" % v, " dB"), 0, 1)
        g3.addWidget(self.slider_tile("voice_sim", "语音听感", 0, 100, 0, lambda v: "%d%%" % v), 0, 2)
        l3.addLayout(g3)
        lay.addWidget(c3)

    def _page_fx_rack(self):
        try:
            from tools.fx_rack_widget import FxRackPage

            _sl_factory = (
                (lambda lo, hi, val, bipolar=False: DesignSlider(lo, hi, val, bipolar=bipolar, flush=True))
                if self._modern else DesignSlider
            )
            self.fx_rack_page = FxRackPage(
                lambda: T, card, slider_factory=_sl_factory, modern=self._modern, parent=self,
            )
            self.fx_rack_page.state_changed.connect(self._on_fx_rack_changed)
            return self.fx_rack_page
        except Exception as exc:
            self.fx_rack_page = None
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            inner = QWidget()
            lay = QVBoxLayout(inner)
            lay.setContentsMargins(20, 18, 20, 20)
            c, cl = card("效果机架模块缺失（正在保护性降级）", "主控台变声仍可正常使用，一键补全后即可启用 12 款效果机架")
            msg = QLabel(
                "检测到你是从 v3.0.x 旧版通过自动更新升级而来，旧版更新器白名单尚未收录新增的效果机架文件"
                "（tools/fx_rack.py 与 tools/fx_rack_widget.py）。\n\n"
                "新版更新器现已就位，点击下方按钮即可自动补全缺失模块并重启（不触碰模型与配置）。\n"
                "（详情：%s）" % exc
            )
            msg.setObjectName("sectionHint")
            msg.setWordWrap(True)
            cl.addWidget(msg)
            row = QHBoxLayout()
            btn_fix = QPushButton("一键补全效果机架模块并重启")
            btn_fix.setObjectName("primary")
            btn_fix.setCursor(Qt.PointingHandCursor)
            btn_fix.clicked.connect(self._repair_current_release)
            self._btn_fx_fix = btn_fix
            self._lbl_fx_fix_status = QLabel("")
            self._lbl_fx_fix_status.setObjectName("sectionHint")
            self._lbl_fx_fix_status.setWordWrap(True)
            row.addWidget(btn_fix)
            row.addWidget(self._lbl_fx_fix_status, 1)
            cl.addLayout(row)
            lay.addWidget(c)
            lay.addStretch(1)
            scroll.setWidget(inner)
            return scroll

    def _repair_current_release(self):
        if _UPDATER_MOD is None or self._upd_busy or self._starting:
            if self._upd_busy and hasattr(self, "_lbl_fx_fix_status"):
                self._lbl_fx_fix_status.setText("正在检查更新，请稍候片刻后再点补全…")
            return
        if self.running:
            self.stop_engine()
        self._save_settings()
        self._set_upd_busy(True)
        self.append_log("正在用新版更新器补全 %s 缺失模块…" % APP_VERSION)
        if hasattr(self, "_lbl_fx_fix_status"):
            self._lbl_fx_fix_status.setText("正在下载并补全 %s 缺失模块…" % APP_VERSION)
        mirror = self.edit_mirror.text().strip() if hasattr(self, "edit_mirror") else self._update_mirror
        w = UpdateInstallWorker(
            APP_VERSION, self._app_install_dir(), APP_VERSION,
            mirror_prefix=mirror, parent=self,
        )
        def _on_stage(s):
            if hasattr(self, "lbl_upd_status"):
                self.lbl_upd_status.setText(s)
            if hasattr(self, "_lbl_fx_fix_status"):
                self._lbl_fx_fix_status.setText(s)
        w.stage.connect(_on_stage)
        w.progress.connect(self._on_update_progress)
        w.done.connect(self._on_update_installed)
        w.failed.connect(self._on_update_install_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._upd_worker = w
        w.start()

    def _on_fx_rack_changed(self, state):
        if self.engine is not None and hasattr(self.engine, "set_fx_rack_state"):
            self.engine.set_fx_rack_state(state)
        # 与主控台上的齿音 / 高音衰减 / 语音听感滑块双向同步（连带刷新数值文本，且防循环触发）
        mods = state.get("modules") or {}
        mounted = set(state.get("order") or [])
        self._preset_guard = True
        self._fx_syncing = True
        try:
            if "deess" in self.sliders and "deesser" in mods:
                dm = mods["deesser"]
                v = int(round(dm.get("amount", 0.0))) if ("deesser" in mounted and dm.get("enabled", False)) else 0
                self.sliders["deess"].setValue(max(0, min(100, v)))
            if "eq_high" in self.sliders and "eq" in mods:
                em = mods["eq"]
                hs = float(em.get("high_shelf_db", 0.0)) if ("eq" in mounted and em.get("enabled", False)) else 0.0
                v = int(round(max(0.0, -hs)))
                self.sliders["eq_high"].setValue(max(0, min(12, v)))
            if "voice_sim" in self.sliders and "voice_sim" in mods:
                vm = mods["voice_sim"]
                v = int(round(vm.get("amount", 0.0))) if ("voice_sim" in mounted and vm.get("enabled", False)) else 0
                self.sliders["voice_sim"].setValue(max(0, min(100, v)))
        finally:
            self._fx_syncing = False
            self._preset_guard = False
        self._schedule_save_settings()

    def _sync_slider_to_fx_rack(self, key, raw, push_engine=True):
        if getattr(self, "_fx_syncing", False):
            return
        if not hasattr(self, "fx_rack_page") or self.fx_rack_page is None:
            return
        if key == "deess":
            st = self.fx_rack_page.update_module_param(
                "deesser", "amount", float(raw),
                enabled=(float(raw) > 0.5), ensure_mounted=(float(raw) > 0.5),
            )
        elif key == "eq_high":
            if float(raw) > 0.05:
                st = self.fx_rack_page.update_module_param(
                    "eq", "high_shelf_db", -float(raw),
                    enabled=True, ensure_mounted=True,
                )
            else:
                cur_hs = self.fx_rack_page.get_module_param("eq", "high_shelf_db", 0.0)
                if cur_hs < 0.0:
                    st = self.fx_rack_page.update_module_param("eq", "high_shelf_db", 0.0)
                else:
                    return
        elif key == "voice_sim":
            st = self.fx_rack_page.update_module_param(
                "voice_sim", "amount", float(raw),
                enabled=(float(raw) > 0.5), ensure_mounted=(float(raw) > 0.5),
            )
        else:
            return
        if push_engine and self.engine is not None and hasattr(self.engine, "set_fx_rack_state"):
            self.engine.set_fx_rack_state(st)

    def _can_apply_named_preset(self):
        timer = getattr(self, "_hot_model_timer", None)
        if (self._starting or self._hot_busy or self._switching_model_ui
                or (timer is not None and timer.isActive()) or not self._current_model):
            return False
        if not self.running:
            return True
        # 热切换失败时界面仍可能选中了另一个模型，不能向旧引擎写入参数。
        return self.engine is not None and getattr(self.engine.cfg, "pth_path", None) == self._abs_pth()

    def _fill_named_presets(self, selected):
        self._selected_named_preset = (
            selected if selected in self.named_presets else next(iter(self.named_presets), "")
        )

    def _voice_snapshot(self):
        values = {k: self.sliders[k].value() for k in VOICE_PRESET_KEYS}
        values["clarity"] = self.chk_clarity.isChecked()
        return values

    def _commit_named_presets(self, updated, selected):
        previous = self.named_presets
        old_name = self._selected_named_preset
        self.named_presets = updated
        self._fill_named_presets(selected)
        if not self._save_settings():
            self.named_presets = previous
            self._fill_named_presets(old_name)
            QMessageBox.warning(self, "预设未保存", "无法写入客户端设置，已保留原来的预设。")
            return False
        return True

    def _prompt_preset_name(self, previous=None):
        text, ok = QInputDialog.getText(
            self, "重命名预设" if previous else "另存为声线预设",
            "预设名称" if previous else "给当前声线取个名称，之后可应用到其他模型。",
            text=previous or "")
        if ok:
            try:
                return preset_name(text, self.named_presets, previous)
            except ValueError as exc:
                QMessageBox.warning(self, "请检查预设名称", str(exc))
        return None

    def _save_named_preset(self):
        name = self._prompt_preset_name()
        if name:
            self._commit_named_presets({**self.named_presets, name: self._voice_snapshot()}, name)

    def _rename_named_preset(self, old):
        if old not in self.named_presets:
            return
        name = self._prompt_preset_name(old)
        if name and name != old:
            updated = {name if k == old else k: v for k, v in self.named_presets.items()}
            self._commit_named_presets(updated, name)

    def _overwrite_named_preset(self, name):
        if name in self.named_presets and QMessageBox.question(
                self, "更新预设", "用当前主控台参数覆盖「%s」？" % name,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self._commit_named_presets({**self.named_presets, name: self._voice_snapshot()}, name)

    def _delete_named_preset(self, name):
        if name in self.named_presets and QMessageBox.question(
                self, "删除预设", "删除「%s」？当前模型的参数会保留。" % name,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            updated = {k: v for k, v in self.named_presets.items() if k != name}
            self._commit_named_presets(updated, self._selected_named_preset)

    def _build_preset_menu(self):
        # 打开时取最新状态，触发时仍由应用/撤销入口复查模型与热切换。
        menu = _style_popup_menu(QMenu(self))
        menu.setToolTipsVisible(True)
        ready = self._can_apply_named_preset()
        current = self._voice_snapshot()
        for name, values in self.named_presets.items():
            action = menu.addAction(name.replace("&", "&&"))
            action.setEnabled(ready)
            if name == self._selected_named_preset and current == values:
                action.setCheckable(True)
                action.setChecked(True)
            if not ready:
                action.setToolTip("请选择模型并等待加载完成")
            elif all(k in values for k in ("pitch", "formant", "naturalness")):
                action.setToolTip("音调 %+d st    声线粗细 %+.2f    真人自然度 %d%%" % (
                    values["pitch"], values["formant"] / 100.0, values["naturalness"]))
            action.triggered.connect(lambda checked=False, n=name: self._apply_named_preset(n))
        if self.named_presets:
            menu.addSeparator()
        if self._preset_undo is not None:
            undo = menu.addAction("撤销上次应用")
            undo.setEnabled(ready)
            undo.triggered.connect(self._undo_named_preset)
        save = menu.addAction("另存为…")
        save.setToolTip("保存当前声线参数，可跨模型使用")
        save.triggered.connect(self._save_named_preset)
        if self.named_presets:
            manage = _style_popup_menu(menu.addMenu("管理预设"))
            for name in self.named_presets:
                sub = _style_popup_menu(manage.addMenu(name.replace("&", "&&")))
                sub.addAction("用当前参数更新…").triggered.connect(
                    lambda checked=False, n=name: self._overwrite_named_preset(n))
                sub.addAction("重命名…").triggered.connect(
                    lambda checked=False, n=name: self._rename_named_preset(n))
                sub.addSeparator()
                sub.addAction("删除…").triggered.connect(
                    lambda checked=False, n=name: self._delete_named_preset(n))
        return menu

    def _show_named_preset_menu(self):
        menu = self._build_preset_menu()
        btn = self.btn_presets
        menu.exec(btn.mapToGlobal(QPoint(0, btn.height() + 4)))
        menu.deleteLater()

    def _set_voice_snapshot(self, values, restore_fx=None):
        # 保留 valueChanged 到文本、引擎、共振峰防抖和索引异步加载的正常路径。
        # 仅抑制逐项自动记忆，在全部应用完成时保存一次当前模型。
        guard = self._preset_guard
        self._preset_guard = True
        try:
            for k in VOICE_PRESET_KEYS:
                if k in values:
                    self.sliders[k].setValue(values[k])
            if "clarity" in values:
                self._restore_clarity(values)
                self._sync_clarity()
            if restore_fx is not None:
                self.fx_rack_page.set_state(restore_fx, silent=True)
                if self.engine is not None and hasattr(self.engine, "set_fx_rack_state"):
                    self.engine.set_fx_rack_state(restore_fx)
        finally:
            self._preset_guard = guard
        self._remember_preset()
        if not self._save_settings():
            QMessageBox.warning(self, "设置未保存", "参数已在本次会话生效，未能写入客户端设置。")

    def _apply_named_preset(self, name):
        values = self.named_presets.get(name)
        if not values or not self._can_apply_named_preset():
            return
        previous = self._selected_named_preset
        self._selected_named_preset = name
        before = self._voice_snapshot()
        if any(before[k] != v for k, v in values.items()):
            rack = getattr(self, "fx_rack_page", None)
            fx_before = rack.get_state() if rack is not None else None
            self._set_voice_snapshot(values)
            fx_after = rack.get_state() if rack is not None else None
            self._preset_undo = (before, fx_before, fx_after)
        elif previous != name:
            self._schedule_save_settings()
        self.lbl_preset.setText("已应用「%s」" % name)

    def _undo_named_preset(self):
        if self._preset_undo is None or not self._can_apply_named_preset():
            return
        before, fx_before, fx_after = self._preset_undo
        self._preset_undo = None
        rack = getattr(self, "fx_rack_page", None)
        # 齿音、EQ 和语音听感会联动挂载模块。撤销时不覆盖后续手动编辑的机架。
        restore = fx_before if rack is not None and rack.get_state() == fx_after else None
        self._set_voice_snapshot(before, restore_fx=restore)
        self.lbl_preset.setText("已恢复应用预设前的参数")

    def _on_clarity_toggled(self, enabled):
        self._remember_preset()
        self._schedule_save_settings()
        self._sync_clarity()

    def _on_singing_c_toggled(self, enabled):
        # 这是跨模型的会话开关。覆盖由引擎处理，不改动原有参数和预设。
        self.lbl_singing_c.setVisible(enabled and not self.chk_singing_c.isHidden())
        self._sync_engine_picker()
        if self.engine is not None:
            self.engine.singing_c_enabled = enabled

    def _sync_clarity(self):
        eng = self.engine
        if eng is None or getattr(self, "_switching_model_ui", False):
            return
        if self.running and eng.cfg.pth_path != self._abs_pth():
            return
        eng.clarity_enabled = self.chk_clarity.isChecked()

    def _restore_clarity(self, preset):
        old = self.chk_clarity.blockSignals(True)
        try:
            self.chk_clarity.setChecked(bool((preset or {}).get("clarity", False)))
        finally:
            self.chk_clarity.blockSignals(old)

    def _capture_preset(self, name):
        if not name:
            return
        entry = {
            k: s.value() for k, s in self.sliders.items() if k in VOICE_PRESET_KEYS
        }
        if hasattr(self, "index_combo"):
            entry["index"] = self.index_combo.currentText().strip() or "（不使用索引）"
        if self.chk_clarity.isChecked():
            entry["clarity"] = True
        self.model_presets[name] = entry

    def _apply_preset(self, name):
        preset = self.model_presets.get(name)
        self._restore_clarity(preset)
        if not preset:
            auto_pitch = _parse_filename_pitch(name)
            if auto_pitch is not None and "pitch" in self.sliders:
                self._preset_guard = True
                try:
                    self.sliders["pitch"].setValue(int(auto_pitch))
                finally:
                    self._preset_guard = False
                self._update_preset_label(False, auto_pitch=auto_pitch, model_name=name)
                return
            self._update_preset_label(False, model_name=name)
            return
        self._preset_guard = True
        try:
            for k, v in preset.items():
                if k not in VOICE_PRESET_KEYS:
                    continue
                s = self.sliders.get(k)
                if s is not None:
                    s.setValue(int(v))
        finally:
            self._preset_guard = False
        self._update_preset_label(True, model_name=name)

    def _remember_preset(self):
        if getattr(self, "_preset_guard", False):
            return
        name = getattr(self, "_current_model", "")
        if not name:
            return
        self._capture_preset(name)
        self._update_preset_label(True, model_name=name)
        self._refresh_model_item_badge(name)

    def _update_preset_label(self, saved, auto_pitch=None, model_name=None):
        if not hasattr(self, "lbl_preset"):
            return
        name = model_name if model_name is not None else getattr(self, "_current_model", "")
        if not name:
            self.lbl_preset.setText("按模型自动保存")
        elif saved:
            self.lbl_preset.setText("已记住此模型的参数")
        elif auto_pitch is not None:
            self.lbl_preset.setText("按文件名设为 %+d st" % int(auto_pitch))
        else:
            self.lbl_preset.setText("调整后自动保存")

    def _sync_output_cushion(self):
        manual = self.chk_manual_cushion.isChecked()
        game = self.chk_game_mode.isChecked()
        self.sliders["output_cushion_ms"].setVisible(manual)
        self.value_edits["output_cushion_ms"].setVisible(manual)
        self.lbl_auto_cushion.setVisible(not manual)
        self.lbl_auto_cushion.setText("自动 · 120–200 ms，优先稳定" if game else "自动 · 通常 35–80 ms")

    def _on_output_mode_changed(self):
        self._sync_output_cushion()
        self._schedule_save_settings()
        if self.running or self._starting:
            self.lbl_restart.setText("缓冲参数已修改，重启音频后生效")
            self.lbl_restart.setVisible(True)

    def _sync_latency_preset(self):
        if not hasattr(self, "_lat_presets"):
            return
        cur = (
            self.sliders["block_time"].value() if "block_time" in self.sliders else -1,
            self.sliders["crossfade_length"].value() if "crossfade_length" in self.sliders else -1,
            self.sliders["extra_time"].value() if "extra_time" in self.sliders else -1,
            self.sliders["lookahead_time"].value() if "lookahead_time" in self.sliders else -1,
        )
        for pb, vals in self._lat_presets:
            pb.blockSignals(True)
            pb.setChecked(cur == vals)
            pb.blockSignals(False)
        tag = getattr(self, "lbl_lat_custom", None)
        if tag is not None:
            tag.setVisible(all(cur != vals for _pb, vals in self._lat_presets))

    def _apply_dialogue_preset(self):
        # 复用滑块的模型预设保存及共振峰防抖，不覆盖设备、缓冲、增益或效果链。
        for key, value in (("pitch", 13), ("naturalness", 75), ("formant", 85)):
            if key != "naturalness" or self._engine_pref != NATIVE:
                self.sliders[key].setValue(value)

    def _apply_latency_preset(self, block_cs, xfade_cs, extra_cs, lookahead_cs=4):
        for key, val in (
            ("block_time", block_cs),
            ("crossfade_length", xfade_cs),
            ("extra_time", extra_cs),
            ("lookahead_time", lookahead_cs),
        ):
            s = self.sliders.get(key)
            if s is not None and (key != "lookahead_time" or self._engine_pref != NATIVE):
                s.setValue(int(val))
        self._sync_latency_preset()
        if self.running:
            self.lbl_restart.setText("缓冲参数已修改，重启音频后生效")
            self.lbl_restart.setVisible(True)

    def _on_auto_gain_toggled(self, checked):
        if self.engine is not None and hasattr(self.engine, "set_auto_gain"):
            self.engine.set_auto_gain(bool(checked))

    def _on_nr_toggled(self, in_nr=None, out_nr=None):
        if self.engine is not None and hasattr(self.engine, "set_noise_reduce"):
            try:
                self.engine.set_noise_reduce(in_nr=in_nr, out_nr=out_nr)
            except Exception:
                pass

    def _on_device_setting_changed(self, *_args):
        self._update_sr_health()
        if self.running and hasattr(self, "lbl_dev_restart"):
            self.lbl_dev_restart.setVisible(True)

    def _on_slider(self, key, raw):
        if getattr(self, "_fx_syncing", False):
            return
        if key in VOICE_PRESET_KEYS:
            self._remember_preset()
        if key == "pitch":
            self._sync_mini_meta()
        if getattr(self, "_switching_model_ui", False) and key in VOICE_PRESET_KEYS:
            if key in ("deess", "eq_high", "voice_sim"):
                self._sync_slider_to_fx_rack(key, raw, push_engine=False)
            return
        no_fx_ui = getattr(self, "fx_rack_page", None) is None
        if key == "voice_sim":
            if self.engine is not None and (no_fx_ui or getattr(self.engine, "fx_rack", None) is None):
                self.engine.set_voice_sim(raw / 100.0)
            self._sync_slider_to_fx_rack(key, raw)
            self._schedule_save_settings()
            return
        if key == "naturalness":
            if self.engine is not None and hasattr(self.engine, "set_naturalness"):
                self.engine.set_naturalness(raw / 100.0)
            self._schedule_save_settings()
            return
        if key == "eq_high":
            if self.engine is not None and (no_fx_ui or getattr(self.engine, "fx_rack", None) is None):
                self.engine.set_eq_high(raw)
            self._sync_slider_to_fx_rack(key, raw)
            self._schedule_save_settings()
            return
        if key == "deess":
            if self.engine is not None and (no_fx_ui or getattr(self.engine, "fx_rack", None) is None):
                self.engine._apply_slider("deess", raw / 100.0)
            self._sync_slider_to_fx_rack(key, raw)
            self._schedule_save_settings()
            return
        if self.engine is not None and key in ("input_gain", "output_gain"):
            self.engine.set_gain(
                self.sliders["input_gain"].value() / 100.0,
                self.sliders["output_gain"].value() / 100.0,
            )
            self._schedule_save_settings()
            return
        if key in BUFFER_KEYS:
            self._sync_latency_preset()
            self._on_output_mode_changed()
            return
        if not self.running:
            self._schedule_save_settings()
            return
        if key == "formant":
            # 防抖 150ms 下发 formant，避免拖动时连续抓 CUDA Graph 导致卡顿和打满缓存
            self._pending_formant = raw / 100.0
            self._formant_timer.start(150)
            self._schedule_save_settings()
            return
        if key == "index_rate":
            path = self._abs_index()
            if not path:
                raw = 0  # 选了“不使用索引”，不能用正占比重新启用引擎中的旧路径。
            rate = raw / 100.0
            request = self._index_request
            pending = request is not None and request.path == path and request.update(rate)
            # 归零时还要立即下发给当前模型，无需等待后台文件读取完成。
            if raw > 0:
                if pending:
                    self._schedule_save_settings()
                    return
                rvc_obj = getattr(self.engine, "rvc", None)
                bundle = getattr(rvc_obj, "_index_bundle", None)
                if rvc_obj is not None and (bundle is None or bundle.path != path):
                    self._queue_index(path, rate)
                    self._schedule_save_settings()
                    return
        scale = {"formant": 100.0, "index_rate": 100.0, "rms_mix_rate": 100.0,
                 "protect": 100.0, "deess": 100.0}.get(key)
        if scale:
            raw = raw / scale
        try:
            self.engine._apply_slider(key, raw)
        except Exception:
            pass
        self._schedule_save_settings()

    def _on_scope_toggled(self, checked):
        on = bool(checked)
        self.wave_panel.setVisible(on)
        self.wave_out.enabled = on
        self.wave_in.enabled = on
        # 始终保留轻量 scope 数据源，避免关闭详细波形时误伤主控台/Mini 实时输出波纹
        if self.engine is not None:
            self.engine.set_scope(True)
        if not on:
            self.wave_out.clear()
            self.wave_in.clear()
        else:
            self.wave_out.update()
            self.wave_in.update()

    @staticmethod
    def _slice_rms(arr, parts=6):
        a = np.asarray(arr, dtype=np.float32).ravel()
        if a.size == 0:
            return []
        step = max(1, a.size // parts)
        return [
            float(np.sqrt(np.mean(a[i : i + step] ** 2) + 1e-12))
            for i in range(0, a.size, step)
        ][:parts]

    def _ui_wave_visible(self):
        main_vis = (
            self.isVisible()
            and not self.isMinimized()
            and hasattr(self, "pages")
            and self.pages.currentIndex() == 0
        )
        mini_vis = hasattr(self, "mini_bar") and self.mini_bar.isVisible()
        return main_vis, mini_vis

    def _poll_wave(self):
        if self.engine is None or not self.running:
            return
        try:
            main_vis, mini_vis = self._ui_wave_visible()
            if not main_vis and not mini_vis:
                if getattr(self.engine, "show_scope", True):
                    self.engine.set_scope(False)
                return
            if not getattr(self.engine, "show_scope", True):
                self.engine.set_scope(True)
            out_chunk, in_chunk = (
                self.engine.pop_scope_chunks()
                if hasattr(self.engine, "pop_scope_chunks")
                else (None, None)
            )
            if out_chunk is not None and out_chunk.size:
                out_rms = float(np.sqrt(np.mean(out_chunk * out_chunk) + 1e-12))
                if main_vis and self.wave_out.enabled:
                    self.wave_out.push(out_chunk)
            else:
                out_rms = float(getattr(self.engine, "out_rms_last", 0.0))
            if in_chunk is not None and in_chunk.size:
                ig = float(getattr(self.engine, "input_gain", 1.0) or 1.0)
                in_rms = float(np.sqrt(np.mean(in_chunk * in_chunk) + 1e-12)) * ig
                if main_vis and self.wave_in.enabled:
                    self.wave_in.push(in_chunk)
            else:
                in_rms = float(getattr(self.engine, "in_rms_last", 0.0))
            raw_mode = self.rb_monitor.isChecked()
            if main_vis:
                self.bar_in.set_rms(in_rms)
                self.bar_out.set_rms(0.0 if self.muted else out_rms)
                self.hero_wave_pill.feed_rms(0.0 if self.muted else out_rms, running=not self.muted)
                if self.muted:
                    txt, st = "⊘ 已静音", "muted"
                elif raw_mode:
                    txt, st = ("● 原声输出" if self.hero_wave_pill.active else "○ 原声待机"), "raw"
                elif self.hero_wave_pill.active:
                    txt, st = "● 正在输出", "active"
                else:
                    txt, st = ("○ 可松开按键" if self._modern else "○ 可松麦"), "idle"
                if self.lbl_hero_ptt.text() != txt:
                    self.lbl_hero_ptt.setText(txt)
                if self._modern and self.lbl_hero_ptt.isHidden():
                    self.lbl_hero_ptt.setVisible(True)
                set_widget_prop(self.lbl_hero_ptt, "state", st)
            if mini_vis:
                self.mini_bar.update_audio(in_rms, out_rms, True, muted=self.muted, raw_mode=raw_mode)
        except Exception:
            return

    def _set_function(self, fn):
        if self.engine is not None:
            self.engine.set_function(fn)
        self.append_log("音频路由：%s" % ("原声直通" if fn == "im" else "变声输出"))

    def _toggle_mute(self):
        self.muted = not self.muted
        if self.engine is not None and hasattr(self.engine, "set_muted"):
            self.engine.set_muted(self.muted)
        if hasattr(self, "btn_mute"):
            self.btn_mute.setText("已静音" if self.muted else "静音")
            set_widget_prop(self.btn_mute, "muted", "true" if self.muted else "false")
        if self.muted:
            self.lbl_hero_ptt.setText("⊘ 已静音")
            set_widget_prop(self.lbl_hero_ptt, "state", "muted")
        elif not self.running:
            self.lbl_hero_ptt.setText("○ 待机")
            set_widget_prop(self.lbl_hero_ptt, "state", "standby")
        self._sync_ptt_visibility()
        if hasattr(self, "mini_bar") and self.mini_bar.isVisible():
            self.mini_bar.update_audio(
                0.0, 0.0, self.running, muted=self.muted, raw_mode=self.rb_monitor.isChecked()
            )
        self.append_log("麦克风：%s" % ("已静音" if self.muted else "已解除静音"))

    def _toggle_raw_voice(self):
        if self.rb_monitor.isChecked():
            self.rb_vc.setChecked(True)
        else:
            self.rb_monitor.setChecked(True)

    def _get_monitor_device(self):
        if not hasattr(self, "monitor_combo") or self.monitor_combo.count() == 0:
            return ""
        data = self.monitor_combo.currentData()
        if data is not None:
            return str(data)
        txt = self.monitor_combo.currentText().strip()
        return "" if txt in ("自动选择耳机", "") or txt.startswith("自动（") else txt

    def _set_monitor_device(self, name):
        if not hasattr(self, "monitor_combo") or self.monitor_combo.count() == 0:
            return
        target = (name or "").strip()
        if target in ("", "自动选择耳机", "__auto__"):
            self.monitor_combo.setCurrentIndex(0)
            return
        for i in range(self.monitor_combo.count()):
            if str(self.monitor_combo.itemData(i) or "") == target:
                self.monitor_combo.setCurrentIndex(i)
                return
        for i in range(1, self.monitor_combo.count()):
            val = str(self.monitor_combo.itemData(i) or "")
            if val and (val.startswith(target) or target.startswith(val)):
                self.monitor_combo.setCurrentIndex(i)
                return
        self.monitor_combo.setCurrentIndex(0)

    def _update_audition_tooltip(self):
        if not hasattr(self, "monitor_combo"):
            return
        disp = self.monitor_combo.currentText() or "自动"
        if hasattr(self, "btn_audition"):
            self.btn_audition.setToolTip(
                "试听回放（当前监听：%s）\n左键开始/回放（静音也能悄声自检）· 右键可快速切换监听设备" % disp
            )
        if hasattr(self, "btn_live_mon"):
            vol = self.sl_mon_vol.value() if hasattr(self, "sl_mon_vol") else 100
            st_txt = "已开启" if self.btn_live_mon.isChecked() else "已关闭"
            self.btn_live_mon.setToolTip(
                "实时监听 / 耳返（%s · 设备：%s · 音量 %d%%）\n左键一键开关（不影响虚拟麦进游戏）· 右键可切换监听设备"
                % (st_txt, disp, vol)
            )

    def _sync_live_monitor_to_engine(self):
        if self.engine is None or not hasattr(self.engine, "set_live_monitor"):
            return
        enabled = self.chk_live_monitor.isChecked() if hasattr(self, "chk_live_monitor") else False
        mon = self._get_monitor_device()
        host = self.host_combo.currentText() if hasattr(self, "host_combo") else ""
        vol = (self.sl_mon_vol.value() / 100.0) if hasattr(self, "sl_mon_vol") else 1.0
        self.engine.set_live_monitor(
            enabled=enabled, preferred_name=mon, preferred_hostapi=host, gain=vol,
        )

    def _on_monitor_changed(self):
        self._update_audition_tooltip()
        self._sync_live_monitor_to_engine()
        self._save_settings()

    def _on_live_monitor_toggled(self, checked):
        on = bool(checked)
        if hasattr(self, "chk_live_monitor") and self.chk_live_monitor.isChecked() != on:
            self.chk_live_monitor.blockSignals(True)
            self.chk_live_monitor.setChecked(on)
            self.chk_live_monitor.blockSignals(False)
        if hasattr(self, "btn_live_mon"):
            if self.btn_live_mon.isChecked() != on:
                self.btn_live_mon.blockSignals(True)
                self.btn_live_mon.setChecked(on)
                self.btn_live_mon.blockSignals(False)
            self.btn_live_mon.setText("监听中" if on else "监听")
            set_widget_prop(self.btn_live_mon, "state", "rec" if on else "idle")
        self._update_audition_tooltip()
        self._sync_live_monitor_to_engine()
        self._save_settings()

    def _on_monitor_volume_changed(self, value):
        val = max(0, min(150, int(value)))
        if hasattr(self, "lbl_mon_vol"):
            self.lbl_mon_vol.setText("%d%%" % val)
        if self.engine is not None and hasattr(self.engine, "set_live_monitor"):
            self.engine.set_live_monitor(gain=val / 100.0)
        self._update_audition_tooltip()

    def _test_monitor_device(self):
        mon = self._get_monitor_device()
        host = self.host_combo.currentText() if hasattr(self, "host_combo") else ""
        excl = self.out_combo.currentText() if hasattr(self, "out_combo") else ""
        if self.engine is not None and hasattr(self.engine, "play_test_tone"):
            ok = self.engine.play_test_tone(
                preferred_name=mon, preferred_hostapi=host, exclude_name=excl,
                on_done=lambda err="": err and self.engine_log.emit("监听测试失败：%s" % err),
            )
            if ok:
                self.btn_test_mon.setText("已播测试音")
                QTimer.singleShot(
                    900, lambda: hasattr(self, "btn_test_mon") and self.btn_test_mon.setText("测试声音")
                )
            return
        self.append_log("引擎加载中，请稍候 2 秒再试测试音")

    def _show_audition_menu(self, pos, anchor=None):
        if not hasattr(self, "monitor_combo") or self.monitor_combo.count() == 0:
            return
        menu = _style_popup_menu(QMenu(self))
        cur = self._get_monitor_device()
        for i in range(self.monitor_combo.count()):
            lbl = self.monitor_combo.itemText(i)
            val = str(self.monitor_combo.itemData(i) or "")
            act = menu.addAction(lbl)
            act.setCheckable(True)
            act.setChecked(val == cur)
            act.triggered.connect(
                lambda _c=False, v=val: (
                    self.monitor_combo.blockSignals(True),
                    self._set_monitor_device(v),
                    self.monitor_combo.blockSignals(False),
                    self._on_monitor_changed(),
                )
            )
        menu.addSeparator()
        a_test = menu.addAction("▶  播放监听测试音")
        a_test.triggered.connect(self._test_monitor_device)
        target = anchor if anchor is not None else self.btn_audition
        menu.exec(target.mapToGlobal(pos))

    def _reset_audition_ui(self):
        self._audition_state = "idle"
        if hasattr(self, "btn_audition"):
            self.btn_audition.setText("试听")
            set_widget_prop(self.btn_audition, "state", "idle")

    def _flash_audition_hint(self, text, ms=1600):
        if not hasattr(self, "btn_audition"):
            return
        self.btn_audition.setText(text)
        QTimer.singleShot(ms, lambda: self._audition_state == "idle" and self._reset_audition_ui())

    def _on_audition_finished(self, err):
        self._reset_audition_ui()
        if err:
            self.append_log("试听提示：%s" % err)
            if "未检测到有效人声" in err:
                self._flash_audition_hint("未录到声音")

    def _toggle_audition(self):
        if self.engine is None:
            return
        if self._audition_state == "play":
            self.engine.stop_audition_playback()
            self._reset_audition_ui()
            return
        if self._audition_state == "rec":
            audio, sr = self.engine.stop_audition()
            mon = self._get_monitor_device()
            host = self.host_combo.currentText() if hasattr(self, "host_combo") else ""
            excl = self.out_combo.currentText() if hasattr(self, "out_combo") else ""
            self._audition_state = "play"
            self.btn_audition.setText("▶ 回放中")
            set_widget_prop(self.btn_audition, "state", "play")
            ok = self.engine.play_audition(
                audio, sr, preferred_name=mon, preferred_hostapi=host, exclude_name=excl,
                on_done=lambda err="": self.audition_finished.emit(err or ""),
            )
            if not ok and self._audition_state != "idle":
                self._reset_audition_ui()
            return
        if not self.running:
            self.append_log("请先点击「开始变声」后再使用试听")
            self._flash_audition_hint("先开始变声")
            return
        self.engine.start_audition(max_seconds=10.0)
        self._audition_state = "rec"
        self.btn_audition.setText("● 点此回放")
        set_widget_prop(self.btn_audition, "state", "rec")
        self.append_log("开始试听采样（说几秒后再点按钮即可通过监听设备回放，静音态也可悄声自检）")

    def _open_calibration(self):
        if self._starting:
            self.append_log("引擎正在启动中，请稍候启动完成后再打开声线校准")
            return
        pth = self._abs_pth()
        if not pth or not os.path.isfile(pth):
            self.append_log("请先在左侧选择一个有效的 .pth 模型后再进行校准")
            return
        try:
            from tools.calib_dialog import CalibrationDialog
        except Exception as exc:  # noqa: BLE001
            self.append_log("校准模块未就绪（请再次点击更新或重新下载完整版）：%s" % exc)
            return
        was_running = bool(self.running)
        if was_running:
            self.append_log("声线校准期间暂停实时变声，完成后将自动恢复")
            self.stop_engine()
        cur_name = self.pth_combo.currentText().strip()
        disp = self._model_display_name(cur_name)
        cat = self._model_categories.get(cur_name, "")
        dlg = CalibrationDialog(
            self, pth, self._abs_index(), disp, category=cat,
            dark=(self.theme == "dark"), cached_user=self._calib_cached_audio,
        )
        dlg.setAttribute(Qt.WA_DeleteOnClose, False)
        still_busy = False
        try:
            accepted = dlg.exec() == QDialog.Accepted
            still_busy = bool(getattr(dlg, "has_running_workers", lambda: False)())
            self._calib_cached_audio = dlg.user_audio_cache()
            if accepted:
                pr, apply_mic = dlg.chosen_preset()
                if pr is not None:
                    prm = pr["params"]
                    keys = ("pitch", "formant", "naturalness", "index_rate", "rms_mix_rate", "protect", "deess", "eq_high")
                    if apply_mic:
                        keys = keys + ("threhold", "input_gain")
                    self._preset_guard = True
                    try:
                        for k in keys:
                            if k in prm and k in self.sliders:
                                self.sliders[k].setValue(int(prm[k]))
                    finally:
                        self._preset_guard = False
                    self._remember_preset()
                    self._save_settings()
                    self._sync_mini_meta()
                    self.append_log(
                        "已应用声线校准【%s】：音调 %+d st · 粗细 %+.2f · 索引 %d%% · 齿音 %d%% · EQ %d dB%s"
                        % (
                            pr["title"], prm["pitch"], prm["formant"] / 100.0,
                            prm["index_rate"], prm["deess"], prm["eq_high"],
                            (" · 门限 %d dB · 增益 %d%%" % (prm["threhold"], prm["input_gain"])) if apply_mic else "",
                        )
                    )
        finally:
            dlg.deleteLater()
        if was_running:
            if still_busy:
                self.append_log("校准后台任务尚未完全退出，为防止显存冲突请稍后手动点击「开始变声」")
            else:
                self.start_engine()

    def _open_offline_convert(self):
        if self._starting:
            self.append_log("引擎正在启动中，请稍候启动完成后再打开离线变声")
            return
        pth = self._abs_pth()
        if not pth or not os.path.isfile(pth):
            self.append_log("请先在左侧选择一个有效的 .pth 模型后再进行离线变声")
            return
        try:
            from tools.offline_dialog import OfflineDialog
        except Exception as exc:  # noqa: BLE001
            self.append_log("离线变声模块未就绪（请再次点击更新或重新下载完整版）：%s" % exc)
            return
        was_running = bool(self.running)
        if was_running:
            self.append_log("离线变声期间暂停实时流以避免显存争用，完成后将自动恢复")
            self.stop_engine()
        cur_name = self.pth_combo.currentText().strip()
        disp = self._model_display_name(cur_name)
        params = {k: s.value() for k, s in self.sliders.items()}
        params["input_nr"] = self.chk_in_nr.isChecked() if hasattr(self, "chk_in_nr") else False
        if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None:
            params["fx_rack"] = self.fx_rack_page.get_state()
        dlg = OfflineDialog(
            self, pth, self._abs_index(), disp, params, dark=(self.theme == "dark"),
        )
        dlg.setAttribute(Qt.WA_DeleteOnClose, False)
        still_busy = False
        try:
            dlg.exec()
            still_busy = bool(getattr(dlg, "has_running_workers", lambda: False)())
        finally:
            dlg.deleteLater()
        if was_running:
            if still_busy:
                self.append_log("离线转换后台任务尚未完全退出，为防止显存冲突请稍后手动点击「开始变声」")
            else:
                self.start_engine()

    def _toggle_running(self):
        if self.running:
            self.stop_engine()
        else:
            self.start_engine()

    def _step_pitch(self, delta):
        s = self.sliders.get("pitch")
        if s is not None:
            s.setValue(max(s.minimum(), min(s.maximum(), s.value() + int(delta))))

    def _remember_mini_pos(self, x, y):
        self._mini_pos = [int(x), int(y)]
        self._save_settings()

    def _set_mini_opacity(self, opacity):
        self._mini_opacity = max(0.55, min(1.0, float(opacity)))
        self.mini_bar.set_bar_opacity(self._mini_opacity)
        self._save_settings()

    def _enter_mini_mode(self):
        self._sync_mini_meta()
        if self.engine is not None:
            self.engine.set_scope(True)
        self.mini_bar.set_bar_opacity(self._mini_opacity)
        self.mini_bar.adjustSize()
        self.hide()
        if self._mini_pos and len(self._mini_pos) == 2:
            self.mini_bar.move(int(self._mini_pos[0]), int(self._mini_pos[1]))
            self.mini_bar.show()
            self.mini_bar._snap_to_screen()
        else:
            self.mini_bar.show()
        self.mini_bar.raise_()
        if not self.running:
            self.mini_bar.update_audio(0.0, 0.0, False, muted=self.muted)

    def _exit_mini_mode(self):
        self.mini_bar.hide()
        if self.engine is not None:
            self.engine.set_scope(True)
        self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    # ---------- 系统托盘 & Windows 原生全局热键 ----------
    def _setup_tray(self, app_icon):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(app_icon, self)
        tray.setToolTip("RVC Studio %s" % APP_VERSION)
        self._tray_popover = TrayPopover(self, app_icon)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self.tray = tray

    def _on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.Context:
            pop = getattr(self, "_tray_popover", None)
            if pop is not None:
                pop.popup_at(QCursor.pos())
        elif reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            pop = getattr(self, "_tray_popover", None)
            if pop is not None and pop.isVisible():
                pop.hide()
            if self.mini_bar.isVisible():
                self.mini_bar.raise_()
                self.mini_bar.activateWindow()
            elif self.isVisible() and not self.isMinimized():
                self.hide()
            else:
                self._exit_mini_mode()

    def _quit_app(self):
        self._force_quit = True
        self.close()

    def _setup_global_hotkeys(self):
        if sys.platform != "win32":
            return
        app = QApplication.instance()
        if app is not None and self._hotkey_filter is None:
            self._hotkey_filter = _WinHotkeyFilter(self._on_win_hotkey)
            app.installNativeEventFilter(self._hotkey_filter)
        self._register_hotkeys()

    def _unregister_hotkeys(self):
        if sys.platform != "win32" or not self._registered_hotkeys:
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            for hk_id in list(self._registered_hotkeys.keys()):
                ctypes.windll.user32.UnregisterHotKey(hwnd, hk_id)
        except Exception:
            pass
        self._registered_hotkeys.clear()

    def _register_hotkeys(self):
        if sys.platform != "win32":
            return
        self._unregister_hotkeys()
        try:
            import ctypes

            hwnd = int(self.winId())
            for hk_id, action in ((9001, "mute"), (9002, "raw")):
                spec = self._hotkey_specs.get(action, "")
                btn = getattr(self, "hk_" + action, None)
                parsed = _parse_win_hotkey(spec)
                if parsed is None:
                    continue
                mods, vk = parsed
                if ctypes.windll.user32.RegisterHotKey(hwnd, hk_id, mods, vk):
                    self._registered_hotkeys[hk_id] = action
                    if btn is not None:
                        btn.setText(spec)
                        btn.setToolTip("点击重新录制全局热键（Esc 清除）")
                else:
                    if btn is not None:
                        btn.setText("%s (占用)" % spec)
                        btn.setToolTip("该快捷键已被其他程序占用，点击可更换为其他按键")
                    self.append_log("全局热键 %s 注册失败（可能被其他程序占用，可在音频设备页重绑）" % spec)
        except Exception:
            pass

    def _on_hotkey_rebound(self, action, spec):
        self._hotkey_specs[action] = spec
        self._register_hotkeys()
        self._save_settings()
        if spec:
            self.append_log("已绑定全局热键（%s）：%s" % ("一键静音" if action == "mute" else "变声/原声", spec))

    def _on_win_hotkey(self, hk_id):
        action = self._registered_hotkeys.get(hk_id)
        if action == "mute":
            self._toggle_mute()
        elif action == "raw":
            self._toggle_raw_voice()

    def _sync_mini_meta(self):
        if not hasattr(self, "mini_bar"):
            return
        pitch = self.sliders["pitch"].value() if "pitch" in self.sliders else 0
        self.mini_bar.sync_meta(
            self._model_display_name(self.pth_combo.currentText()), pitch, self.running, self._last_delay_ms
        )

    def _apply_run_ui(self, running, status_text=None):
        self.chk_singing_c.setEnabled(not running and not self._starting)
        self._sync_engine_picker()
        self.btn_start.setEnabled(self.engine is not None)
        self.btn_start.setText("■  停止变声" if running else "▶  开始变声")
        self.btn_start.setObjectName("primaryRunning" if running else "primary")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        if running:
            self.chip_status.setText(status_text or "● 运行中")
            set_widget_prop(self.chip_status, "state", "active")
        else:
            self.lbl_output_status.hide()
            self.chip_status.setText(status_text or "● 待机")
            set_widget_prop(self.chip_status, "state", "standby")
            if self.muted:
                self.lbl_hero_ptt.setText("⊘ 已静音")
                set_widget_prop(self.lbl_hero_ptt, "state", "muted")
            else:
                self.lbl_hero_ptt.setText("○ 待机")
                set_widget_prop(self.lbl_hero_ptt, "state", "standby")
            self.hero_wave_pill.clear()
            self.bar_in.clear()
            self.bar_out.clear()
            if hasattr(self, "mini_bar"):
                self.mini_bar.update_audio(0.0, 0.0, False, muted=self.muted)
        self._sync_ptt_visibility(running)
        self._sync_mini_meta()

    def _sync_ptt_visibility(self, running=None):
        """新布局：未运行且未静音时隐藏输出状态胶囊，避免与「● 待机」重复。"""
        if not self._modern or not hasattr(self, "lbl_hero_ptt"):
            return
        run = self.running if running is None else running
        self.lbl_hero_ptt.setVisible(bool(run or self.muted))

    # ---------- engine ----------
    def _ensure_engine(self):
        return self.engine

    def _log_config_failure(self, message, **flags):
        for hint in self._config_diagnostics.failure(message, **flags):
            self.append_log(hint)

    def append_log(self, message):
        text = str(message).strip()
        self.log_view.appendPlainText(text)
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())
        try:
            LOGGER.info("%s", text)
        except Exception:
            logging.getLogger("rvc_studio").exception("failed to write application log")

    def _abs_pth(self):
        return self._resolve_model_file(self.pth_combo.currentText())

    def _abs_index(self):
        return self._resolve_index_file(self.index_combo.currentText())

    def _load_settings(self):
        data = None
        primary_error = None
        for candidate in (SETTINGS_PATH, SETTINGS_PATH + ".bak"):
            if not os.path.exists(candidate):
                continue
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if not isinstance(loaded, dict):
                    raise ValueError("设置文件根节点必须是 JSON 对象")
                data = loaded
                if candidate != SETTINGS_PATH:
                    LOGGER.warning("primary settings invalid; loaded backup: %s", candidate)
                    self.append_log("主设置文件无法读取，已从备份恢复设置")
                break
            except Exception as exc:  # noqa: BLE001
                if candidate == SETTINGS_PATH:
                    primary_error = exc
                LOGGER.warning("failed to load settings %s: %s", candidate, exc)
        if data is None:
            if primary_error is not None:
                self.append_log("设置文件读取失败，将使用默认设置：%s" % primary_error)
            self._fill_models()
            # 全新 1227 底包仅自带 AstraF0，避免首次开流即请求不存在的 RMVPE。
            # 有设置文件（包括可恢复的 .bak）时始终尊重原来的选择。
            if (os.path.isfile(os.path.join(RVC_DIR, "assets", "astraf0.pt"))
                    and not any(os.path.isfile(os.path.join(RVC_DIR, name)) for name in
                                ("assets/rmvpe/rmvpe.pt", "rmvpe.pt"))):
                self.cmb_engine.setCurrentIndex(self.cmb_engine.findData(NATIVE))
            return

        self.model_presets = data.get("model_presets") or {}
        bounds = {k: (s.minimum(), s.maximum()) for k, s in self.sliders.items()}
        self.named_presets = read_named_presets(data.get("named_presets"), bounds)
        self._fill_named_presets(str(data.get("selected_named_preset") or ""))
        self.pinned_models = list(data.get("pinned_models") or [])
        self.model_aliases = dict(data.get("model_aliases") or {})
        raw_dirs = data.get("extra_model_dirs") or []
        norm_dirs = []
        seen_d = {os.path.normcase(os.path.abspath(WEIGHTS_DIR))}
        for d in raw_dirs:
            s = str(d or "").strip()
            if not s:
                continue
            nd = os.path.normpath(os.path.abspath(s))
            k = os.path.normcase(nd)
            if k not in seen_d:
                seen_d.add(k)
                norm_dirs.append(nd)
        self.extra_model_dirs = norm_dirs
        self._update_dir_button_hint()
        saved_theme = data.get("theme", "light")
        if saved_theme != self.theme:
            self._apply_theme(saved_theme)

        def set_combo(combo, value, editable):
            if not value:
                return
            idx = combo.findText(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            elif editable:
                combo.setCurrentText(value)

        self._preset_guard = True
        try:
            self._fill_models()
            set_combo(self.pth_combo, data.get("pth"), True)
            self._current_model = self.pth_combo.currentText().strip()
            self._restore_clarity(self.model_presets.get(self._current_model))
            saved_idx = data.get("index")
            if saved_idx:
                self._set_index_combo_text(saved_idx)
            elif self._current_model:
                self._set_index_combo_text(self._pick_index_for_model(self._current_model))
            self._on_index_changed(self.index_combo.currentText(), from_model_switch=True)
        finally:
            self._preset_guard = False
        routes = data.get("asio_routes")
        self._asio_routes = routes if isinstance(routes, dict) else {}
        host = str(data.get("host") or "").strip()
        if host.upper() == "ASIO":
            host = next((self.host_combo.itemText(i) for i in range(self.host_combo.count())
                         if self.host_combo.itemText(i).strip().upper() == "ASIO"), "ASIO")
            if self.host_combo.findText(host) < 0:
                self.host_combo.addItem(host)
        saved_asio = data.get("input") if host.upper() == "ASIO" else ""
        self._asio_last_device = str(saved_asio or data.get("asio_last_device") or "")
        prev_host = self.host_combo.currentText()
        self._restore_route_item(self.host_combo, host)
        if self.host_combo.currentText() == prev_host and self._is_asio_host():
            self._fill_devices()
        if not self._is_asio_host():
            self._restore_route_item(self.in_combo, data.get("input"))
            self._restore_route_item(self.out_combo, data.get("output"))
            self._update_sr_health()
        if hasattr(self, "monitor_combo"):
            self.monitor_combo.blockSignals(True)
            self._set_monitor_device(data.get("monitor_device"))
            self.monitor_combo.blockSignals(False)
        if hasattr(self, "sl_mon_vol"):
            try:
                mvol = max(0, min(150, int(data.get("monitor_volume", 100))))
            except Exception:
                mvol = 100
            self.sl_mon_vol.blockSignals(True)
            self.sl_mon_vol.setValue(mvol)
            self.sl_mon_vol.blockSignals(False)
            if hasattr(self, "lbl_mon_vol"):
                self.lbl_mon_vol.setText("%d%%" % mvol)
        live_mon_on = bool(data.get("live_monitor", False))
        if hasattr(self, "chk_live_monitor"):
            self.chk_live_monitor.blockSignals(True)
            self.chk_live_monitor.setChecked(live_mon_on)
            self.chk_live_monitor.blockSignals(False)
        if hasattr(self, "btn_live_mon"):
            self.btn_live_mon.blockSignals(True)
            self.btn_live_mon.setChecked(live_mon_on)
            self.btn_live_mon.blockSignals(False)
            self.btn_live_mon.setText("监听中" if live_mon_on else "监听")
            set_widget_prop(self.btn_live_mon, "state", "rec" if live_mon_on else "idle")
        self._update_audition_tooltip()
        self.rb_sr_model.setChecked(data.get("sr_type") == "sr_model")
        self.rb_sr_dev.setChecked(data.get("sr_type") != "sr_model")
        self._engine_pref, f0 = preferences(data)
        blocked = self.cmb_engine.blockSignals(True)
        self.cmb_engine.setCurrentIndex(self.cmb_engine.findData(self._engine_pref))
        self.cmb_engine.blockSignals(blocked)
        self.rb_pm.setChecked(f0 == "pm")
        self.rb_rmvpe.setChecked(f0 == "rmvpe")
        self.rb_fcpe.setChecked(f0 == "fcpe")
        self.chk_scope.setChecked(bool(data.get("show_scope", False)))
        self.chk_in_nr.setChecked(bool(data.get("input_nr", False)))
        self.chk_out_nr.setChecked(bool(data.get("output_nr", False)))
        self.chk_wasapi.setChecked(bool(data.get("wasapi_exclusive", False)))
        self.chk_linked_speech.setChecked(data.get("linked_speech") is True)
        if hasattr(self, "chk_auto_gain"):
            self.chk_auto_gain.setChecked(bool(data.get("auto_gain", True)))
        act = str(data.get("close_action") or "ask")
        self._set_close_action(act if act in ("ask", "tray", "quit") else "ask", save=False)
        if hasattr(self, "chk_auto_start"):
            self.chk_auto_start.setChecked(bool(data.get("auto_start", False)))
        if hasattr(self, "chk_auto_update"):
            self.chk_auto_update.blockSignals(True)
            self.chk_auto_update.setChecked(bool(data.get("auto_update", True)))
            self.chk_auto_update.blockSignals(False)
        self._update_mirror = str(data.get("update_mirror") or "").strip()
        if hasattr(self, "edit_mirror"):
            self.edit_mirror.setText(self._update_mirror)
        if "hotkey_mute" in data:
            self._hotkey_specs["mute"] = str(data.get("hotkey_mute") or "")
        if "hotkey_raw" in data:
            self._hotkey_specs["raw"] = str(data.get("hotkey_raw") or "")
        if hasattr(self, "hk_mute"):
            self.hk_mute.set_hotkey(self._hotkey_specs["mute"])
        if hasattr(self, "hk_raw"):
            self.hk_raw.set_hotkey(self._hotkey_specs["raw"])
        mp = data.get("mini_pos")
        if isinstance(mp, list) and len(mp) == 2:
            self._mini_pos = [int(mp[0]), int(mp[1])]
        try:
            self._mini_opacity = max(0.55, min(1.0, float(data.get("mini_opacity", 0.96))))
        except Exception:
            self._mini_opacity = 0.96
        self._infer_device_pref = str(data.get("infer_device") or "auto").strip() or "auto"
        self._precision_pref = str(data.get("precision_mode") or "auto").strip().lower() or "auto"
        self._cuda_graph_pref = bool(data.get("cuda_graph_enabled", True))
        self._fill_infer_devices()
        self._sync_precision_combo()
        self._sync_cuda_graph_checkbox()
        self._raw_fx_rack_backup = data.get("fx_rack") if isinstance(data.get("fx_rack"), dict) else None
        self._preset_guard = True
        try:
            self.chk_game_mode.setChecked(data.get("game_mode") is True)
            self.chk_manual_cushion.setChecked(data.get("manual_output_cushion") is True)
            for key, value in (data.get("sliders") or {}).items():
                if key in self.sliders:
                    try:
                        self.sliders[key].setValue(int(value))
                    except Exception:
                        pass
        finally:
            self._preset_guard = False
        if self._current_model:
            self._update_preset_label(
                self._current_model in self.model_presets, model_name=self._current_model
            )
        if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None:
            if isinstance(data.get("fx_rack"), dict):
                self.fx_rack_page.set_state(data["fx_rack"], silent=True)
            else:
                self._sync_slider_to_fx_rack("deess", self.sliders["deess"].value())
                self._sync_slider_to_fx_rack("eq_high", self.sliders["eq_high"].value())
                self._sync_slider_to_fx_rack("voice_sim", self.sliders["voice_sim"].value())
        self._sync_latency_preset()

    def _schedule_save_settings(self):
        if getattr(self, "_preset_guard", False) or getattr(self, "_switching_model_ui", False):
            return
        tmr = getattr(self, "_save_timer", None)
        if tmr is not None:
            tmr.start()
        else:
            self._save_settings()

    def _save_settings(self):
        tmr = getattr(self, "_save_timer", None)
        if tmr is not None and tmr.isActive():
            tmr.stop()
        data = {
            "pth": self.pth_combo.currentText(),
            "index": self.index_combo.currentText(),
            "host": self.host_combo.currentText(),
            "enable_asio": self.chk_asio.isChecked(),
            "input": self.in_combo.currentText(),
            "output": self.out_combo.currentText(),
            "asio_last_device": self._asio_last_device,
            "asio_routes": self._asio_routes,
            "monitor_device": self._get_monitor_device(),
            "live_monitor": self.chk_live_monitor.isChecked() if hasattr(self, "chk_live_monitor") else False,
            "monitor_volume": self.sl_mon_vol.value() if hasattr(self, "sl_mon_vol") else 100,
            "sr_type": "sr_model" if self.rb_sr_model.isChecked() else "sr_device",
            "engine_mode": self._engine_pref,
            "f0method": "pm" if self.rb_pm.isChecked() else ("fcpe" if self.rb_fcpe.isChecked() else "rmvpe"),
            "show_scope": self.chk_scope.isChecked(),
            "input_nr": self.chk_in_nr.isChecked(),
            "output_nr": self.chk_out_nr.isChecked(),
            "wasapi_exclusive": self.chk_wasapi.isChecked(),
            "linked_speech": self.chk_linked_speech.isChecked(),
            "auto_gain": self.chk_auto_gain.isChecked() if hasattr(self, "chk_auto_gain") else True,
            "close_action": self._close_action,
            "auto_start": self.chk_auto_start.isChecked() if hasattr(self, "chk_auto_start") else False,
            "auto_update": self.chk_auto_update.isChecked() if hasattr(self, "chk_auto_update") else True,
            "update_mirror": self.edit_mirror.text().strip() if hasattr(self, "edit_mirror") else self._update_mirror,
            "hotkey_mute": self._hotkey_specs.get("mute", ""),
            "hotkey_raw": self._hotkey_specs.get("raw", ""),
            "mini_pos": self._mini_pos,
            "mini_opacity": round(float(self._mini_opacity), 2),
            "infer_device": getattr(self, "_infer_device_pref", "auto"),
            "precision_mode": getattr(self, "_precision_pref", "auto"),
            "cuda_graph_enabled": bool(getattr(self, "_cuda_graph_pref", True)),
            "game_mode": self.chk_game_mode.isChecked(),
            "manual_output_cushion": self.chk_manual_cushion.isChecked(),
            "sliders": {k: s.value() for k, s in self.sliders.items()},
            "model_presets": self.model_presets,
            "named_presets": self.named_presets,
            "selected_named_preset": self._selected_named_preset,
            "pinned_models": self.pinned_models,
            "model_aliases": self.model_aliases,
            "extra_model_dirs": list(self.extra_model_dirs),
            "fx_rack": (
                self.fx_rack_page.get_state()
                if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None
                else getattr(self, "_raw_fx_rack_backup", None)
            ),
            "theme": self.theme,
            "layout_mode": getattr(self, "_layout_pref", "classic"),
        }
        tmp = SETTINGS_PATH + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            with open(tmp, "r", encoding="utf-8") as f:
                json.load(f)
            if os.path.exists(SETTINGS_PATH):
                try:
                    shutil.copy2(SETTINGS_PATH, SETTINGS_PATH + ".bak")
                except OSError:
                    LOGGER.exception("failed to create settings backup")
            os.replace(tmp, SETTINGS_PATH)
            return True
        except Exception as exc:  # noqa: BLE001
            self.append_log("保存设置失败：%s" % exc)
            try:
                LOGGER.exception("save settings failed")
            except Exception:
                pass
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False

    def _collect_values(self):
        eng = self._ensure_engine()
        v = dict(vars(eng.cfg))
        asio = self._is_asio_host()
        mic = self.asio_in_combo.currentData() if asio else 0
        out = self.asio_out_combo.currentData() if asio else (0, True)
        v.update({
            "pth_path": self._abs_pth(),
            "index_path": self._abs_index(),
            "sg_hostapi": self.host_combo.currentText(),
            "sg_wasapi_exclusive": self.chk_wasapi.isChecked() and not asio,
            "linked_speech": self.chk_linked_speech.isChecked() and not self.chk_singing_c.isChecked(),
            "sg_input_device": self.in_combo.currentText(),
            "sg_output_device": self.out_combo.currentText(),
            "asio_input_channel": mic if mic is not None else -1,
            "asio_output_channel": out[0] if out else -1,
            "asio_output_stereo": out[1] if out else False,
            "sr_model": self.rb_sr_model.isChecked(),
            "sr_device": self.rb_sr_dev.isChecked(),
            "threhold": self.sliders["threhold"].value(),
            "pitch": self.sliders["pitch"].value(),
            "formant": self.sliders["formant"].value() / 100.0,
            "index_rate": self.sliders["index_rate"].value() / 100.0,
            "rms_mix_rate": self.sliders["rms_mix_rate"].value() / 100.0,
            "protect": self.sliders["protect"].value() / 100.0 if "protect" in self.sliders else 0.33,
            "deess": self.sliders["deess"].value() / 100.0,
            "block_time": self.sliders["block_time"].value() / 100.0,
            "crossfade_length": self.sliders["crossfade_length"].value() / 100.0,
            "extra_time": self.sliders["extra_time"].value() / 100.0,
            "lookahead_time": self.sliders["lookahead_time"].value() / 100.0 if "lookahead_time" in self.sliders else 0.04,
            "game_mode": self.chk_game_mode.isChecked(),
            "output_cushion_ms": self.sliders["output_cushion_ms"].value() if self.chk_manual_cushion.isChecked() else 0,
            "engine_mode": self._engine_pref,
            "pm": self.rb_pm.isChecked(),
            "rmvpe": self.rb_rmvpe.isChecked(),
            "fcpe": self.rb_fcpe.isChecked(),
            "I_noise_reduce": self.chk_in_nr.isChecked(),
            "O_noise_reduce": self.chk_out_nr.isChecked(),
            "show_scope": self.chk_scope.isChecked(),
            "infer_device": getattr(self, "_infer_device_pref", "auto"),
            "precision_mode": getattr(self, "_precision_pref", "auto"),
            "cuda_graph_enabled": bool(getattr(self, "_cuda_graph_pref", True)),
        })
        return v

    def start_engine(self, *, recovering=False):
        if self.running or self._starting:
            return
        if self.engine is None:
            self.append_log("引擎还在加载，请稍候…")
            return
        eng = self._ensure_engine()
        values = self._collect_values()
        if self._is_asio_host() and not self._asio_route_ready():
            self._switch_page(2)
            self._update_sr_health()
            self.append_log(self.lbl_sr_health.text())
            return
        eng.deesser_amount = values["deess"]
        eng.clarity_enabled = self.chk_clarity.isChecked()
        eng.singing_c_enabled = self.chk_singing_c.isChecked()
        eng.set_scope(True)
        eng.set_function("im" if self.rb_monitor.isChecked() else "vc")
        if hasattr(eng, "set_muted"):
            eng.set_muted(self.muted)
        eng.set_eq_high(self.sliders["eq_high"].value())
        eng.set_voice_sim(self.sliders["voice_sim"].value() / 100.0)
        if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None and hasattr(eng, "set_fx_rack_state"):
            eng.set_fx_rack_state(self.fx_rack_page.get_state())
        if hasattr(eng, "set_naturalness") and "naturalness" in self.sliders:
            eng.set_naturalness(self.sliders["naturalness"].value() / 100.0)
        if hasattr(eng, "set_auto_gain") and hasattr(self, "chk_auto_gain"):
            eng.set_auto_gain(self.chk_auto_gain.isChecked())
        eng.set_gain(self.sliders["input_gain"].value() / 100.0,
                     self.sliders["output_gain"].value() / 100.0)
        self._sync_live_monitor_to_engine()
        self._device_retry_used = recovering
        self._active_route = (
            values["sg_hostapi"],
            values["sg_input_device"],
            values["sg_output_device"],
        )
        self.lbl_restart.setText("缓冲参数已修改，重启音频后生效")
        self.lbl_restart.setVisible(False)
        if hasattr(self, "lbl_dev_restart"):
            self.lbl_dev_restart.setVisible(False)
        self._save_settings()
        self._config_diagnostics = ConfigDiagnostics()
        self.append_log("加载模型 %s …" % os.path.basename(values["pth_path"]))
        self.btn_start.setEnabled(False)
        self.btn_start.setText("正在启动…")
        self._starting = True
        self.cmb_engine.setEnabled(False)
        self.chk_singing_c.setEnabled(False)
        self.chk_linked_speech.setEnabled(False)
        # 工作线程会重建 PortAudio 设备表，期间不能从 UI 并发枚举或打开监听。
        self._routing_card.setEnabled(False)
        w = EngineWorker(eng, values, parent=self)
        w.log.connect(self.append_log)
        w.ready.connect(self._on_ready)
        w.failed.connect(self._on_failed)
        w.device_failed.connect(self._on_device_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self.worker = w
        w.start()

    def _on_ready(self):
        self._starting = False
        self._routing_card.setEnabled(True)
        self.running = True
        self._sync_loaded_index()
        if self._active_route and self._active_route[0].strip().upper() != "ASIO":
            self.refresh_devices(scan_models=False, reinit=False)
        self.lbl_sr.setText("实际采样率: %d Hz" % self.engine.cfg.samplerate)
        recovery = getattr(self.engine, "device_recovery", "")
        if self._device_retry_used:
            recovery = "音频中断后已重新连接原设备" + ("，" + recovery if recovery else "")
        if recovery:
            self.lbl_sr_health.setObjectName("greenHint")
            self.lbl_sr_health.setText("✓ " + recovery)
            self.lbl_sr_health.style().unpolish(self.lbl_sr_health)
            self.lbl_sr_health.style().polish(self.lbl_sr_health)
            self.append_log(recovery)
        self._last_scope_seq = -1
        self._in_rms_q = []
        self._out_rms_q = []
        self._apply_run_ui(True, "● 运行中")
        self.status_timer.start(200)
        self.device_timer.start()
        self.wave_timer.start()
        self._poll_status()

    def _on_device_failed(self, message):
        self._on_failed(message, device=True)

    def _on_failed(self, message, *, device=False):
        self._starting = False
        self._routing_card.setEnabled(True)
        self.running = False
        self._active_route = None
        self._apply_run_ui(False, "● 启动失败")
        self.append_log("启动失败：%s" % message)
        self._log_config_failure(message)
        if device:
            self.refresh_devices(scan_models=False, reinit=False)
            self._switch_page(2)
        QMessageBox.warning(self, "音频设备启动失败" if device else "启动失败", message)

    def stop_engine(self):
        self._cancel_index_request()
        if self.engine is not None:
            try:
                self.engine.stop_stream()
            except Exception as exc:  # noqa: BLE001
                self.append_log("停止异常：%s" % exc)
        self.status_timer.stop()
        self.device_timer.stop()
        self.wave_timer.stop()
        self._formant_timer.stop()
        self._hot_model_timer.stop()
        self._hot_pending = None
        if hasattr(self, "_hot_queue") and self._hot_queue:
            self._hot_queue.clear()
        self._pending_formant = None
        if getattr(self, "_save_timer", None) is not None and self._save_timer.isActive():
            self._save_settings()
        self._reset_audition_ui()
        self.wave_out.clear()
        self.wave_in.clear()
        self.running = False
        self._active_route = None
        self._update_sr_health()
        if hasattr(self, "lbl_dev_restart"):
            self.lbl_dev_restart.setVisible(False)
        self._last_delay_ms = 0
        self.stat_sr.setText("— Hz")
        self.stat_delay.setText("0 ms")
        self.stat_infer.setText("0 ms")
        self.stat_cb_avg.setText("—")
        self.stat_cb_p95.setText("—")
        self.stat_cb_p99.setText("—")
        self.stat_overrun.setText("0 / 0")
        if hasattr(self, "stat_precision"):
            self.stat_precision.setText("—")
        self._update_index_badge()
        self.lbl_side_stat.setText("待机 · 延迟 0 ms · 溢出 0")
        self._apply_run_ui(False, "● 待机")

    def _check_devices(self):
        route = self._active_route
        if not self.running or self.engine is None or not route or getattr(self.engine, "_faulted", False):
            return
        from tools.audio_backend import sd, device_error_code
        host, mic, output = route
        try:
            stream = self.engine.stream
            if stream is not None and stream.active:
                api = next((a for a in sd.query_hostapis() if a["name"] == host), None)
                devices = sd.query_devices()
                available = [devices[i] for i in api["devices"]] if api else []
                if (any(d["name"] == mic and d["max_input_channels"] > 0 for d in available)
                        and any(d["name"] == output and d["max_output_channels"] > 0 for d in available)):
                    return
        except (sd.PortAudioError, IndexError) as exc:
            LOGGER.warning("读取声卡状态失败：%s", exc)
            if device_error_code(exc) not in (-9996, -9988, -9985):
                return

        # 沿用原有的设备定时器。每次用户启动只允许一次即时重连，禁止后台轮询开麦。
        self.append_log("音频流已中断，正在检查原设备。")
        self.stop_engine()
        refreshed = self.refresh_devices(scan_models=False)
        selected = (self.host_combo.currentText(), self.in_combo.currentText(), self.out_combo.currentText())
        if (refreshed and not self._device_retry_used and selected == route and not self._is_asio_host()
                and all(combo.currentIndex() >= 0 and combo.model().item(combo.currentIndex()).isEnabled()
                        and sum(combo.itemText(i) == combo.currentText() for i in range(combo.count())) == 1
                        for combo in (self.in_combo, self.out_combo))):
            self.append_log("检测到原设备，尝试重新连接。")
            self.start_engine(recovering=True)
            return
        self._apply_run_ui(False, "● 设备已断开")
        self.lbl_restart.setText("音频已中断，请在音频设备页检查连接后重新启动")
        self.lbl_restart.setVisible(True)
        self.append_log(self.lbl_restart.text())

    def _poll_status(self):
        if self.engine is None:
            return
        try:
            st = self.engine.status()
        except Exception:
            return
        if st["running"]:
            for hint in self._config_diagnostics.poll(st, loading=self._hot_busy):
                self.append_log(hint)
            self._last_delay_ms = int(st["delay_ms"])
            ov = int(st.get("overflows", 0))
            uf = int(st.get("underflows", 0))
            be = st.get("index_backend", "none")
            on_perf_page = hasattr(self, "pages") and self.pages.currentIndex() == 3
            if on_perf_page:
                self.stat_sr.setText("%d Hz" % st["sr"])
                self.stat_delay.setText("%d ms" % st["delay_ms"])
                self.stat_infer.setText("%d ms" % st["infer_ms"])
                cb_avg = float(st.get("cb_avg_ms", 0.0))
                blk_ms = max(1.0, float(st.get("block_ms", 250) or 250))
                load_pct = int(round(cb_avg / blk_ms * 100.0))
                self.stat_cb_avg.setText("%.1f ms (%d%%)" % (cb_avg, load_pct))
                self.stat_cb_p95.setText("%.1f ms" % st.get("cb_p95_ms", 0.0))
                self.stat_cb_p99.setText("%.1f ms" % st.get("cb_p99_ms", 0.0))
                self.stat_overrun.setText("%d / %d" % (ov, uf))
                if "output_cushion_ms" in st:
                    mode = ""
                    if st.get("game_mode"):
                        mode = "游戏模式 · GPU 优先调度" if st.get("game_gpu_priority") else "游戏模式 · 常规调度"
                    ring = int(st.get("output_underruns", 0))
                    summary = "输出缓冲 %d ms  ·  应用欠载 %d 次  ·  设备欠载 %d 次" % (
                        st["output_cushion_ms"], ring, max(0, uf - ring))
                    self.lbl_output_status.setText(mode + "  ·  " + summary if mode else summary)
                    self.lbl_output_status.show()
                if hasattr(self, "stat_index"):
                    fp = "FP32 · " if st.get("vocoder_fp32") else "FP16 · "
                    self.stat_index.setText(
                        fp + ("GPU" if be == "gpu_fp16" else ("CPU" if be == "cpu_faiss" else "无索引"))
                    )
                if hasattr(self, "stat_precision"):
                    if st.get("full_fp32"):
                        self.stat_precision.setText("FP32")
                    elif st.get("vocoder_fp32"):
                        self.stat_precision.setText("混合")
                    else:
                        self.stat_precision.setText("FP16")
            if be != getattr(self, "_last_badge_be", None):
                self._last_badge_be = be
                self._update_index_badge(backend=be)
            side_txt = "运行 · %d ms · 溢出 %d" % (st["delay_ms"], ov + uf)
            if self.lbl_side_stat.text() != side_txt:
                self.lbl_side_stat.setText(side_txt)
            if hasattr(self, "mini_bar") and self.mini_bar.isVisible():
                self._sync_mini_meta()
            if hasattr(self, "fx_rack_page") and self.fx_rack_page is not None and self.fx_rack_page.isVisible():
                self.fx_rack_page.update_meters(st.get("fx_meters") or {})

    # ---------- 自动更新、历史版本切换与本地备份回滚 ----------
    @staticmethod
    def _app_install_dir():
        return APP_DIR

    def _on_mirror_edited(self):
        self._update_mirror = self.edit_mirror.text().strip() if hasattr(self, "edit_mirror") else ""
        self._save_settings()

    def _jump_to_update_card(self):
        if self._modern:
            self._switch_page(4)
            sc = getattr(self, "_settings_scroll", None)
            if sc is not None and hasattr(self, "_update_card"):
                QTimer.singleShot(40, lambda: sc.ensureWidgetVisible(self._update_card, 0, 24))
            return
        self._switch_page(2)
        if hasattr(self, "_device_scroll") and hasattr(self, "_update_card"):
            QTimer.singleShot(40, lambda: self._device_scroll.ensureWidgetVisible(self._update_card, 0, 24))

    def _open_releases_page(self):
        url = getattr(_UPDATER_MOD, "RELEASES_WEB_URL", "https://github.com/Mavic-png/rvc-ui-/releases")
        QDesktopServices.openUrl(QUrl(url))

    def _refresh_backups(self):
        if not hasattr(self, "backup_combo"):
            return
        items = _UPDATER_MOD.list_backups(self._app_install_dir()) if _UPDATER_MOD is not None else []
        self.backup_combo.blockSignals(True)
        self.backup_combo.clear()
        if not items:
            self.backup_combo.addItem("（暂无本地备份）", "")
        else:
            for b in items:
                ver = b.get("version") or "未知"
                ts = b.get("created_at") or b.get("name", "")
                tgt = b.get("target_version") or ""
                lbl = "%s · %s%s" % (ver, ts, ("（切向 %s 前）" % tgt) if tgt else "")
                self.backup_combo.addItem(lbl, b["name"])
        self.backup_combo.blockSignals(False)
        if hasattr(self, "btn_restore_bak"):
            self.btn_restore_bak.setEnabled(bool(items) and not self._upd_busy)

    def _set_upd_busy(self, busy):
        self._upd_busy = bool(busy)
        for attr in ("btn_check_upd", "ver_combo", "backup_combo", "_btn_fx_fix"):
            w = getattr(self, attr, None)
            if w is not None:
                w.setEnabled(not busy)
        if hasattr(self, "btn_apply_upd"):
            tag = str(self.ver_combo.currentData() or "") if hasattr(self, "ver_combo") else ""
            self.btn_apply_upd.setEnabled((not busy) and bool(tag) and tag != APP_VERSION)
        if hasattr(self, "btn_restore_bak"):
            has_bak = bool(self.backup_combo.currentData()) if hasattr(self, "backup_combo") else False
            self.btn_restore_bak.setEnabled((not busy) and has_bak)

    def _maybe_auto_check_update(self):
        if _UPDATER_MOD is None or self._upd_busy:
            return
        if hasattr(self, "chk_auto_update") and not self.chk_auto_update.isChecked():
            return
        self._start_check_updates(silent=True)

    def _start_check_updates(self, silent=False):
        if _UPDATER_MOD is None or self._upd_busy:
            return
        mirror = self.edit_mirror.text().strip() if hasattr(self, "edit_mirror") else self._update_mirror
        self._set_upd_busy(True)
        if not silent and hasattr(self, "lbl_upd_status"):
            self.lbl_upd_status.setText("正在连接 GitHub 拉取发布版本列表…")
        w = UpdateCheckWorker(mirror_prefix=mirror, parent=self)
        w.loaded.connect(lambda items, s=silent: self._on_releases_loaded(items, s))
        w.failed.connect(lambda err, s=silent: self._on_releases_failed(err, s))
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._upd_worker = w
        w.start()

    def _on_releases_loaded(self, items, silent):
        self._releases = list(items or [])
        self._set_upd_busy(False)
        if not self._releases:
            if not silent and hasattr(self, "lbl_upd_status"):
                self.lbl_upd_status.setText("未获取到已发布版本，请稍后再试或检查网络")
            return
        stable_rel = next((r for r in self._releases if not r.get("prerelease")), self._releases[0])
        latest = stable_rel["tag"]
        has_new = _UPDATER_MOD is not None and (not stable_rel.get("prerelease")) and _UPDATER_MOD.is_newer(latest, APP_VERSION)
        if hasattr(self, "btn_upd_badge"):
            self.btn_upd_badge.setText("↑ %s" % latest)
            self.btn_upd_badge.setVisible(bool(has_new))
        if hasattr(self, "ver_combo"):
            self.ver_combo.blockSignals(True)
            self.ver_combo.clear()
            for idx, r in enumerate(self._releases):
                tag = r["tag"]
                dt = r.get("published_at") or ""
                tags = []
                if idx == 0:
                    tags.append("最新")
                if tag == APP_VERSION:
                    tags.append("当前")
                suffix = ("（%s）" % " · ".join(tags)) if tags else ""
                lbl = "%s%s%s" % (tag, suffix, (" · " + dt) if dt else "")
                self.ver_combo.addItem(lbl, tag)
            self.ver_combo.setCurrentIndex(0)
            self.ver_combo.blockSignals(False)
            self._on_ver_selected()
        if hasattr(self, "lbl_upd_status"):
            if has_new:
                self.lbl_upd_status.setText("发现新版本 %s（当前 %s），可一键更新或下拉选择任意历史版本" % (latest, APP_VERSION))
            else:
                self.lbl_upd_status.setText("已是最新版本 %s（共拉取 %d 个可切换版本）" % (APP_VERSION, len(self._releases)))
        if has_new:
            self.append_log("检测到新版本 %s（当前 %s），可在「音频设备 → 版本与自动更新」一键升级" % (latest, APP_VERSION))

    def _on_releases_failed(self, err, silent):
        self._set_upd_busy(False)
        if not silent:
            if hasattr(self, "lbl_upd_status"):
                self.lbl_upd_status.setText("检查更新失败：%s（可填写加速镜像或点「发布页」手动查看）" % err)
            self.append_log("检查更新失败：%s" % err)

    def _on_ver_selected(self):
        if not hasattr(self, "ver_combo"):
            return
        tag = str(self.ver_combo.currentData() or "")
        rel = next((r for r in self._releases if r.get("tag") == tag), None)
        if hasattr(self, "upd_notes"):
            body = (rel.get("body") or "").strip() if rel else ""
            if body:
                self.upd_notes.setPlainText(body)
                self.upd_notes.setVisible(True)
            else:
                self.upd_notes.setVisible(False)
        if hasattr(self, "btn_apply_upd"):
            can_apply = (not self._upd_busy) and bool(tag) and tag != APP_VERSION
            self.btn_apply_upd.setEnabled(can_apply)
            if tag == APP_VERSION:
                self.btn_apply_upd.setText("当前版本")
            elif _UPDATER_MOD is not None and _UPDATER_MOD.is_newer(tag, APP_VERSION):
                self.btn_apply_upd.setText("立即更新")
            else:
                self.btn_apply_upd.setText("切换至此版本")

    def _apply_selected_version(self):
        if _UPDATER_MOD is None or self._upd_busy or self._starting:
            return
        tag = str(self.ver_combo.currentData() or "")
        if not tag or tag == APP_VERSION:
            return
        rel = next((r for r in self._releases if r.get("tag") == tag), None)
        is_up = _UPDATER_MOD.is_newer(tag, APP_VERSION)
        extra = ""
        if _UPDATER_MOD.parse_version(tag) < (3, 0, 12):
            extra = "\n\n注意：v3.0.12 之前的历史版本不含内置更新器界面；如需切回最新版，可直接用 backups/ 备份或覆盖新版文件。"
        ret = QMessageBox.question(
            self,
            "确认%s版本" % ("更新" if is_up else "切换"),
            "即将将客户端从 %s %s为 %s。\n\n"
            "· 仅替换本仓库客户端模块，保留模型、索引与全部设置\n"
            "· 替换前会自动将当前版本备份到 backups/ 目录%s\n\n是否继续？"
            % (APP_VERSION, "升级" if is_up else "切换", tag, extra),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ret != QMessageBox.Yes:
            return
        if self.running:
            self.stop_engine()
        self._save_settings()
        mirror = self.edit_mirror.text().strip() if hasattr(self, "edit_mirror") else self._update_mirror
        self._set_upd_busy(True)
        self.lbl_upd_status.setText("正在准备下载 %s …" % tag)
        w = UpdateInstallWorker(
            tag, self._app_install_dir(), APP_VERSION,
            mirror_prefix=mirror, zip_url=(rel.get("zip_url") if rel else None),
            parent=self,
        )
        w.stage.connect(lambda s: hasattr(self, "lbl_upd_status") and self.lbl_upd_status.setText(s))
        w.progress.connect(self._on_update_progress)
        w.done.connect(self._on_update_installed)
        w.failed.connect(self._on_update_install_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._upd_worker = w
        w.start()

    def _on_update_progress(self, done, total):
        if total > 0:
            pct = min(100, int(done * 100 / total))
            txt = "正在下载更新包… %d%%（%.1f / %.1f KB）" % (pct, done / 1024.0, total / 1024.0)
        else:
            txt = "正在下载更新包… %.1f KB" % (done / 1024.0)
        if hasattr(self, "lbl_upd_status"):
            self.lbl_upd_status.setText(txt)
        if hasattr(self, "_lbl_fx_fix_status"):
            self._lbl_fx_fix_status.setText(txt)

    def _on_update_installed(self, res):
        self._set_upd_busy(False)
        self._refresh_backups()
        tag = res.get("tag", "")
        n_files = len(res.get("applied") or [])
        self.lbl_upd_status.setText("已安装 %s（更新 %d 个文件，已自动备份），重启客户端生效" % (tag, n_files))
        self.append_log("版本已切换至 %s（%d 个文件，备份：%s）" % (tag, n_files, res.get("backup_name", "")))
        ret = QMessageBox.question(
            self, "更新完成",
            "已成功将客户端切换至 %s（原版本已自动备份）。\n\n是否立即重启 RVC Studio 使新版本生效？" % tag,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ret == QMessageBox.Yes:
            self._restart_self()

    def _on_update_install_failed(self, err):
        self._set_upd_busy(False)
        if hasattr(self, "lbl_upd_status"):
            self.lbl_upd_status.setText("版本切换失败：%s" % err)
        if hasattr(self, "_lbl_fx_fix_status"):
            self._lbl_fx_fix_status.setText("补全失败：%s" % err)
        self.append_log("版本切换失败：%s" % err)
        QMessageBox.warning(self, "版本切换失败", "%s" % err)

    def _restore_selected_backup(self):
        if _UPDATER_MOD is None or self._upd_busy or self._starting or not hasattr(self, "backup_combo"):
            return
        bname = str(self.backup_combo.currentData() or "")
        if not bname:
            return
        ret = QMessageBox.question(
            self, "确认恢复本地备份",
            "即将从本地备份 %s 恢复客户端文件（保留当前模型与用户设置）。是否继续？" % bname,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ret != QMessageBox.Yes:
            return
        if self.running:
            self.stop_engine()
        self._save_settings()
        self._set_upd_busy(True)
        self.lbl_upd_status.setText("正在校验并恢复备份 %s …" % bname)
        w = BackupRestoreWorker(self._app_install_dir(), bname, APP_VERSION, parent=self)
        w.done.connect(self._on_backup_restored)
        w.failed.connect(self._on_update_install_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._upd_worker = w
        w.start()

    def _on_backup_restored(self, res):
        self._set_upd_busy(False)
        ver = res.get("version") or res.get("backup_name", "")
        self.lbl_upd_status.setText("已恢复备份 %s，重启客户端生效" % ver)
        self.append_log("已恢复本地备份：%s" % ver)
        ret = QMessageBox.question(
            self, "恢复完成",
            "已成功恢复本地备份（%s）。是否立即重启 RVC Studio？" % ver,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ret == QMessageBox.Yes:
            self._restart_self()

    def _drain_live_workers(self, timeout_ms=10000):
        """请求取消并等待后台线程退出；超时仍未退出的线程脱离父对象托管，彻底杜绝 0xC0000409 析构崩溃。"""
        for w in list(getattr(self, "_live_workers", ())):
            if w is None:
                continue
            try:
                if hasattr(w, "request_cancel"):
                    w.request_cancel()
                elif hasattr(w, "request_stop"):
                    w.request_stop()
                if w.isRunning():
                    w.wait(timeout_ms)
                if w.isRunning():
                    # 脱离前先断开全部信号，防止孤儿线程回调已析构的 Studio/Dialog
                    for sig_name in ("done", "ok", "failed", "progress", "finished"):
                        sig = getattr(w, sig_name, None)
                        if sig is not None:
                            try:
                                sig.disconnect()
                            except Exception:
                                pass
                    w.setParent(None)
                    _ORPHAN_STUDIO_WORKERS.append(w)
                    w.finished.connect(
                        lambda _w=w: (
                            _ORPHAN_STUDIO_WORKERS.remove(_w) if _w in _ORPHAN_STUDIO_WORKERS else None,
                            _w.deleteLater(),
                        )
                    )
            except Exception:
                pass
        if hasattr(self, "_live_workers"):
            self._live_workers.clear()

    def _restart_self(self):
        """先停引擎与后台线程并单次落盘配置，再释放单实例锁原地拉起新版进程并退出。"""
        self._drain_live_workers(timeout_ms=5000)
        if self.running:
            self.stop_engine()
        elif self.engine is not None:
            try:
                self.engine.stop_stream()
            except Exception:
                pass
        self._save_settings()
        self._stop_load_spinner()
        self._unregister_hotkeys()
        self._stop_wakeup_server()
        global _INSTANCE_LOCK
        old_lock = _INSTANCE_LOCK
        if old_lock is not None:
            try:
                old_lock.unlock()
            except Exception:
                pass
            _INSTANCE_LOCK = None
        try:
            script = os.path.join(APP_DIR, "rvc_studio_qt.py")
            if not os.path.isfile(script):
                script = os.path.abspath(__file__)
            popen_kw = {"cwd": os.path.dirname(script), "close_fds": True}
            if sys.platform == "win32":
                popen_kw["creationflags"] = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )
            subprocess.Popen([sys.executable, "-X", "utf8", script], **popen_kw)
        except Exception as exc:  # noqa: BLE001
            # 拉起失败时恢复单实例锁与热键，避免旧实例裸奔
            if old_lock is not None:
                try:
                    if old_lock.tryLock(50):
                        _INSTANCE_LOCK = old_lock
                except Exception:
                    pass
            try:
                self._register_hotkeys()
            except Exception:
                pass
            self._start_wakeup_server()
            QMessageBox.warning(self, "重启失败", "自动拉起新进程失败：%s\n请手动重新打开客户端。" % exc)
            return
        self._skip_close_save = True
        self._force_quit = True
        self.close()

    def _set_close_action(self, action, save=True):
        self._close_action = action if action in ("ask", "tray", "quit") else "ask"
        mapping = {
            "ask": getattr(self, "rb_close_ask", None),
            "tray": getattr(self, "rb_close_tray", None),
            "quit": getattr(self, "rb_close_quit", None),
        }
        for k, btn in mapping.items():
            if btn is not None:
                btn.blockSignals(True)
                btn.setChecked(k == self._close_action)
                btn.blockSignals(False)
        if save:
            self._save_settings()

    def _bring_to_front(self):
        """从托盘、迷你条或最小化状态强制恢复主窗口到前台。"""
        if self.tray is not None:
            try:
                if not self.tray.isVisible():
                    self.tray.show()
            except Exception:
                pass
        self._exit_mini_mode()
        if _WIN_USER32 is not None:
            try:
                _WIN_USER32.SetForegroundWindow(int(self.winId()))
            except Exception:
                pass

    def _start_wakeup_server(self):
        """监听本地单实例唤起管道：用户再次启动客户端时直接把隐藏窗口唤回前台。"""
        self._stop_wakeup_server()
        try:
            from PySide6.QtNetwork import QLocalServer

            name = _wakeup_server_name()
            QLocalServer.removeServer(name)
            srv = QLocalServer(self)
            if not srv.listen(name):
                return
            srv.newConnection.connect(self._on_wakeup_connection)
            self._wakeup_server = srv
        except Exception:
            self._wakeup_server = None

    def _stop_wakeup_server(self):
        srv = getattr(self, "_wakeup_server", None)
        self._wakeup_server = None
        if srv is not None:
            try:
                srv.close()
                srv.deleteLater()
            except Exception:
                pass

    def _on_wakeup_connection(self):
        srv = getattr(self, "_wakeup_server", None)
        if srv is None:
            return
        while srv.hasPendingConnections():
            sock = srv.nextPendingConnection()
            if sock is None:
                continue
            try:
                sock.waitForReadyRead(200)
                cmd = bytes(sock.readAll()).strip().upper()
                if cmd in (b"", b"SHOW"):
                    self._bring_to_front()
                    sock.write(b"OK\n")
                    sock.flush()
                    sock.waitForBytesWritten(200)
            except Exception:
                pass
            finally:
                try:
                    sock.disconnectFromServer()
                    sock.deleteLater()
                except Exception:
                    pass

    def _hide_to_tray(self):
        self._save_settings()
        if self.tray is not None:
            try:
                if not self.tray.isVisible():
                    self.tray.show()
            except Exception:
                pass
        if (
            self.tray is None
            or not QSystemTrayIcon.isSystemTrayAvailable()
            or not self.tray.isVisible()
        ):
            # 托盘不可见时绝不隐藏窗口，改为普通最小化留在任务栏防止程序“失踪”
            self.showMinimized()
            return
        self.hide()
        if self.engine is not None and not (hasattr(self, "mini_bar") and self.mini_bar.isVisible()):
            self.engine.set_scope(False)
        if not self._tray_notified and self.tray is not None:
            self._tray_notified = True
            try:
                self.tray.showMessage(
                    "RVC Studio",
                    "已最小化到右下角系统托盘（若未看到请点任务栏「^」箭头，再次双击启动也可直接唤回窗口）",
                    QSystemTrayIcon.Information,
                    3500,
                )
            except Exception:
                pass

    def closeEvent(self, event):
        if not self._force_quit and self.tray is not None:
            act = self._close_action
            if act == "ask":
                dlg = CloseConfirmDialog(
                    self, running=self.running, dark=(self.theme == "dark")
                )
                if dlg.exec() != QDialog.Accepted:
                    event.ignore()
                    return
                act = dlg.choice()
                if dlg.remember():
                    self._set_close_action(act, save=True)
            if act == "tray":
                self._hide_to_tray()
                event.ignore()
                return
        self._stop_load_spinner()
        self._unregister_hotkeys()
        self._stop_wakeup_server()
        if not getattr(self, "_skip_close_save", False):
            self._save_settings()
        if getattr(self, "_tray_popover", None) is not None:
            try:
                self._tray_popover.close()
            except Exception:
                pass
        if self.tray is not None:
            try:
                self.tray.hide()
            except Exception:
                pass
        if hasattr(self, "mini_bar") and self.mini_bar is not None:
            try:
                self.mini_bar.close()
            except Exception:
                pass
        # 先取消并等待全部后台线程退出（超时脱离父对象托管），再无条件停流，杜绝析构闪退与流泄漏
        self._drain_live_workers(timeout_ms=10000)
        if self.running:
            self.stop_engine()
        elif self.engine is not None:
            try:
                self.engine.stop_stream()
            except Exception:
                pass
        super().closeEvent(event)
        app = QApplication.instance()
        if app is not None:
            app.quit()


def _install_crash_log():
    import faulthandler

    try:
        fh = open(ERROR_LOG, "a", encoding="utf-8")
        faulthandler.enable(fh)
    except Exception:
        pass
    _install_early_excepthook()


_INSTANCE_LOCK = None


def _wakeup_server_name():
    user = re.sub(r"[^0-9A-Za-z_.-]", "_", os.environ.get("USERNAME") or os.environ.get("USER") or "default")
    return "Mavic_RVCStudio_Qt_Wakeup_%s" % user


def _try_wakeup_existing_instance(timeout_ms=800):
    """向已在后台运行的主实例发送唤起指令，成功把隐藏窗口拉回前台时返回 True。"""
    try:
        from PySide6.QtNetwork import QLocalSocket

        sock = QLocalSocket()
        sock.connectToServer(_wakeup_server_name())
        if not sock.waitForConnected(timeout_ms):
            return False
        sock.write(b"SHOW\n")
        sock.flush()
        sock.waitForBytesWritten(300)
        ok = sock.waitForReadyRead(timeout_ms)
        reply = bytes(sock.readAll()).strip().upper() if ok else b""
        sock.disconnectFromServer()
        return reply == b"OK"
    except Exception:
        return False


def main():
    _install_crash_log()
    if sys.platform == "win32":
        try:
            import ctypes
            try:
                # 声明 Per-Monitor DPI Aware V2，避免 4K 150%/175% 缩放下系统位图拉伸导致文字发糊
                ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            except Exception:
                try:
                    ctypes.windll.shcore.SetProcessDpiAwareness(2)
                except Exception:
                    pass
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Mavic.RVCStudio.v29")
        except Exception:
            pass
    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(make_app_icon())

    from PySide6.QtCore import QLockFile
    lock = QLockFile(os.path.join(tempfile.gettempdir(), "rvc_studio_qt.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(1500):
        if _try_wakeup_existing_instance():
            return
        QMessageBox.warning(
            None,
            "RVC Studio",
            "已经有一个 RVC Studio 正在后台运行。\n\n"
            "请点击任务栏右下角「^」折叠图标找到 RVC Studio 恢复窗口；\n"
            "若仍未看到，可在任务管理器结束 pythonw.exe 后重新打开。",
        )
        return
    global _INSTANCE_LOCK
    _INSTANCE_LOCK = lock
    tick = make_tick_icon(os.path.join(tempfile.gettempdir(), "rvc_qt_tick_light.png"), T["TICK"])
    arrow = make_arrow_icon(os.path.join(tempfile.gettempdir(), "rvc_qt_arrow_light.png"), T["SECOND"])
    app.setStyleSheet(build_qss(T, tick, arrow))
    font = QFont("Microsoft YaHei UI", 10)
    font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(font)
    win = Studio()
    win._start_wakeup_server()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
