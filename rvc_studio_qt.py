#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVC STUDIO · PySide6 客户端（靛蓝瓷设计 token，已接 rvc_engine）。

设计 token 来自歸藏 guizang-design：
  paper #f1f3f5 / ink #0a1f3d / accent #315d93 / line #d8dde3
"""
import glob
import json
import logging
import shutil

import numpy as np
import os
import re
import sys
import tempfile
import time

from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtCore import QPointF
from PySide6.QtGui import (
    QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF,
)
from PySide6.QtWidgets import (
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
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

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


RVC_DIR = _detect_rvc_dir()
WEIGHTS_DIR = os.path.join(RVC_DIR, "assets", "weights")
LOGS_DIR = os.path.join(RVC_DIR, "logs")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "rvc_studio_qt_settings.json")
DIAG_DIR = os.path.join(RVC_DIR, "diagnostics")
BUFFER_KEYS = {"block_time", "crossfade_length", "extra_time"}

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

PAPER = "#F7F6F2"
SIDEBAR = "#F1EFEA"
INK = "#18181B"
ACCENT = "#18181B"
ACCENT_DARK = "#27272A"
LINE = "#E5E3DC"
TRACK = "#E6E4DD"
SECOND = "#52525B"
HELPER = "#78756E"
WHITE = "#FFFFFF"
GREEN = "#15803D"
GREEN_BG = "#DCFCE7"
AMBER = "#B45309"

QSS = f"""
QWidget {{
    background: {PAPER};
    color: {INK};
    font-family: "Microsoft YaHei UI", "Segoe UI";
    font-size: 12px;
}}
QLabel {{ background: transparent; }}
QWidget#winRoot {{ background: transparent; }}
QFrame#appShell {{
    background: {PAPER};
    border: 1px solid #DDDAD1;
    border-radius: 16px;
}}
QWidget#rightPane {{
    background: {PAPER};
    border-top-right-radius: 15px;
    border-bottom-right-radius: 15px;
}}
QFrame#sidebar {{
    background: {SIDEBAR};
    border-right: 1px solid {LINE};
    border-top-left-radius: 15px;
    border-bottom-left-radius: 15px;
}}
QPushButton#winCtrl {{
    background: transparent;
    color: {HELPER};
    border: none;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#winCtrl:hover {{ background: #EAE7DF; color: {INK}; }}
QPushButton#winClose {{
    background: transparent;
    color: {HELPER};
    border: none;
    border-radius: 7px;
    font-size: 14px;
    font-weight: 600;
}}
QPushButton#winClose:hover {{ background: #FEE2E2; color: #B91C1C; }}
QFrame#card {{
    background: {WHITE};
    border: 1px solid {LINE};
    border-radius: 14px;
}}
QFrame#subTile {{
    background: {PAPER};
    border: 1px solid #ECEAE3;
    border-radius: 10px;
}}
QLabel#cardTitle {{
    color: {INK};
    font-size: 12px;
    font-weight: 600;
}}
QLabel#sectionHint {{ color: {HELPER}; font-size: 11px; }}
QLabel#fieldLabel {{ color: {SECOND}; font-size: 12px; }}
QLineEdit#valueEdit {{
    color: {INK};
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: 12px;
    font-weight: 600;
    background: transparent;
    border: none;
    padding: 0;
}}
QLabel#statusPill {{
    background: {PAPER};
    border: 1px solid {LINE};
    border-radius: 11px;
    padding: 3px 10px;
    color: {SECOND};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#hint {{ color: {HELPER}; font-size: 11px; }}
QLineEdit, QComboBox {{
    background: {WHITE};
    border: 1px solid {LINE};
    border-radius: 9px;
    padding: 6px 10px;
    color: {INK};
    selection-background-color: {INK};
}}
QComboBox:hover, QLineEdit:focus {{ border-color: #C4C1B8; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {WHITE};
    border: 1px solid {LINE};
    selection-background-color: {SIDEBAR};
    selection-color: {INK};
    color: {INK};
    outline: none;
}}
QLineEdit#modelSearch {{
    background: {WHITE};
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11px;
    color: {INK};
}}
QLineEdit#modelSearch:focus {{ border-color: #B8B4AA; }}
QListWidget#modelList {{
    background: transparent;
    border: none;
    outline: none;
    font-size: 12px;
}}
QListWidget#modelList::item {{
    padding: 5px 9px;
    border-radius: 8px;
    color: {SECOND};
    margin-bottom: 1px;
}}
QListWidget#modelList::item:disabled {{
    color: {HELPER};
    font-size: 10px;
    padding: 6px 4px 2px 4px;
    background: transparent;
}}
QListWidget#modelList::item:hover:!disabled {{ background: #E9E6DF; color: {INK}; }}
QListWidget#modelList::item:selected {{ background: {INK}; color: {WHITE}; font-weight: 600; }}
QPushButton#primary {{
    background: {GREEN};
    color: {WHITE};
    border: none;
    border-radius: 11px;
    padding: 10px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#primary:hover {{ background: #166534; }}
QPushButton#primary:disabled {{ background: #CFCBC2; color: {WHITE}; }}
QPushButton#primaryRunning {{
    background: {INK};
    color: {WHITE};
    border: none;
    border-radius: 11px;
    padding: 10px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#primaryRunning:hover {{ background: {ACCENT_DARK}; }}
QPushButton#navBtn {{
    background: transparent;
    color: {SECOND};
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 8px 11px;
    text-align: left;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#navBtn:hover {{ background: #E9E6DF; color: {INK}; }}
QPushButton#navBtn[active="true"] {{
    background: {WHITE};
    color: {INK};
    border: 1px solid {LINE};
    font-weight: 600;
}}
QPushButton#segBtn {{
    background: transparent;
    color: {HELPER};
    border: none;
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#segBtn:checked {{
    background: {WHITE};
    color: {INK};
    border: 1px solid #DDDAD1;
    font-weight: 600;
}}
QPushButton#ghost {{
    background: {WHITE};
    color: {INK};
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
}}
QPushButton#ghost:hover {{ border-color: #B8B4AA; background: {PAPER}; }}
QPushButton#miniStep {{
    background: {SIDEBAR};
    color: {INK};
    border: 1px solid {LINE};
    border-radius: 6px;
    padding: 2px 7px;
    font-weight: 600;
}}
QPushButton#miniStep:hover {{ background: #E5E2DA; }}
QCheckBox, QRadioButton {{ background: transparent; color: {INK}; spacing: 7px; }}
QCheckBox::indicator {{
    width: 14px; height: 14px;
    border: 1px solid #CFCBC2;
    border-radius: 4px;
    background: {WHITE};
}}
QCheckBox::indicator:hover {{ border-color: {INK}; }}
QCheckBox::indicator:checked {{
    background: {INK};
    border-color: {INK};
    image: url(__TICK__);
}}
QPlainTextEdit {{
    background: {PAPER};
    border: 1px solid {LINE};
    border-radius: 10px;
    color: {SECOND};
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
    background: #D6D3CA;
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: #B8B4AA; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}
"""


class DesignSlider(QSlider):
    """扁平轨道 + 强调色填充 + 描边圆钮；bipolar=True 时从中心填充。"""

    def __init__(self, lo, hi, val, bipolar=False):
        super().__init__(Qt.Horizontal)
        self.setRange(lo, hi)
        self.setValue(val)
        self.bipolar = bipolar
        self._hover = False
        self.setFixedHeight(26)
        self.setCursor(Qt.PointingHandCursor)

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event):
        try:
            self._paint()
        except Exception:
            pass

    def _paint(self):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cy = h / 2.0
        left, right = 11.0, w - 11.0
        span = max(1.0, right - left)
        rng = max(1, self.maximum() - self.minimum())
        ratio = (self.value() - self.minimum()) / rng
        pos = left + span * ratio

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(TRACK))
        p.drawRoundedRect(int(left), int(cy - 2), int(span), 4, 2, 2)

        start = left + span / 2.0 if self.bipolar else left
        p.setBrush(QColor(ACCENT))
        if abs(pos - start) > 0.5:
            x0, x1 = sorted((start, pos))
            p.drawRoundedRect(int(x0), int(cy - 2), int(x1 - x0), 4, 2, 2)

        radius = 7.0 if not self._hover else 7.8
        p.setPen(QPen(QColor(WHITE), 2.0))
        p.setBrush(QColor(INK))
        p.drawEllipse(QRectF(pos - radius, cy - radius, radius * 2, radius * 2))


def make_tick_icon(path):
    from PySide6.QtCore import QPointF

    img = QImage(14, 14, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(WHITE))
    pen.setWidthF(2.0)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPolyline([QPointF(3.0, 7.4), QPointF(6.0, 10.4), QPointF(11.0, 4.4)])
    p.end()
    img.save(path)
    return path


def make_app_icon():
    """绘制暖墨圆角声波品牌图标（用于窗口、任务栏与侧栏标识，取代默认 Qt 图标）。"""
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
    wrap.setStyleSheet(f"background: {SIDEBAR}; border: 1px solid {LINE}; border-radius: 9px;")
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

    def __init__(self, fill_color=GREEN, height=6):
        super().__init__()
        self.fill_color = QColor(fill_color)
        self.level = 0.0
        self.setFixedHeight(height)

    def set_rms(self, rms):
        db = 20.0 * float(np.log10(max(float(rms), 1e-6)))
        norm = max(0.0, min(1.0, (db + 55.0) / 48.0))
        self.level = norm if norm > self.level else self.level * 0.72 + norm * 0.28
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
        p.setBrush(QColor(TRACK))
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)
        if self.level > 0.01:
            fw = max(h, w * self.level)
            col = QColor("#DC2626") if self.level > 0.92 else self.fill_color
            p.setBrush(col)
            p.drawRoundedRect(QRectF(0, 0, fw, h), r, r)


class SmoothWavePill(QWidget):
    """暖纸胶囊输出波形：变声正在出声时平滑起伏并亮起，归平即可安心松麦。"""

    def __init__(self, height=38, active_color=GREEN):
        super().__init__()
        self.active_color = QColor(active_color)
        self.idle_color = QColor("#B8B4AA")
        self.env = 0.0
        self.phase = 0.0
        self.active = False
        self.setFixedHeight(height)

    def feed_rms(self, rms, running=True):
        if not running:
            self.env = 0.0
            self.active = False
            self.update()
            return
        db = 20.0 * float(np.log10(max(float(rms), 1e-6)))
        target = max(0.0, min(1.0, (db + 48.0) / 36.0))
        self.env = target if target > self.env else self.env * 0.68 + target * 0.32
        self.active = self.env > 0.08
        self.phase += 0.34 if self.active else 0.08
        self.update()

    def clear(self):
        self.env = 0.0
        self.active = False
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if w < 16 or h < 12:
            return
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        bg = QColor("#F3FAF5") if self.active else QColor(PAPER)
        bd = QColor("#BBF7D0") if self.active else QColor(LINE)
        p.setBrush(bg)
        p.setPen(QPen(bd, 1.0))
        p.drawRoundedRect(rect, 11.0, 11.0)

        pad_x = 12.0
        span = max(4.0, w - pad_x * 2)
        mid = h / 2.0
        amp = (h * 0.36) * self.env
        path = QPainterPath()
        steps = max(36, int(span / 2.5))
        for i in range(steps + 1):
            u = i / steps
            x = pad_x + u * span
            window = np.sin(np.pi * u) ** 1.35
            wave = (
                np.sin(u * np.pi * 5.0 + self.phase) * 0.65
                + np.sin(u * np.pi * 9.0 - self.phase * 1.4) * 0.35
            )
            y = mid + wave * amp * window
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        col = self.active_color if self.active else self.idle_color
        pen = QPen(col, 2.2 if self.active else 1.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setBrush(Qt.NoBrush)
        p.setPen(pen)
        p.drawPath(path)


def field_row(label, widget):
    row = QHBoxLayout()
    row.setSpacing(12)
    lab = QLabel(label)
    lab.setObjectName("fieldLabel")
    lab.setFixedWidth(78)
    row.addWidget(lab)
    row.addWidget(widget, 1)
    return row


class WaveformWidget(QWidget):
    """滚动波形：镜像填充 + 自适应增益 + 网格。"""

    def __init__(self, color):
        super().__init__()
        self.color = QColor(color)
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
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if w < 10 or h < 10:
            return

        clip = QPainterPath()
        clip.addRoundedRect(0, 0, w, h, 9, 9)
        p.setClipPath(clip)
        p.fillRect(0, 0, w, h, QColor(WHITE))

        p.setPen(QPen(QColor("#EFECE4"), 1))
        for i in (1, 3):
            y = int(h * i / 4)
            p.drawLine(0, y, w, y)
        p.setPen(QPen(QColor("#F4F2EC"), 1))
        for i in (1, 2, 3):
            x = int(w * i / 4)
            p.drawLine(x, 0, x, h)

        p.setPen(QPen(QColor("#E2DFD7"), 1))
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
        mid = h / 2.0
        amp = (h - 14) / 2.0

        tops, bottoms = [], []
        for x in range(cols):
            seg = data[x * step:(x + 1) * step]
            if seg.size == 0:
                continue
            hi = float(seg.max()) * gain
            lo = float(seg.min()) * gain
            hi = max(-1.0, min(1.0, hi))
            lo = max(-1.0, min(1.0, lo))
            tops.append((x + 1, mid - hi * amp))
            bottoms.append((x + 1, mid - lo * amp))
        if len(tops) < 2:
            return

        poly = QPolygonF(
            [QPointF(x, y) for x, y in tops]
            + [QPointF(x, y) for x, y in reversed(bottoms)]
        )
        fill = QColor(self.color)
        fill.setAlpha(62)
        p.setPen(Qt.NoPen)
        p.setBrush(fill)
        p.drawPolygon(poly)

        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(self.color, 1.4))
        p.drawPolyline([QPointF(x, y) for x, y in tops])
        p.drawPolyline([QPointF(x, y) for x, y in bottoms])

        p.setPen(QColor(HELPER))
        p.setFont(QFont("Microsoft YaHei UI", 7))
        if gain > 1.5:
            p.drawText(self.rect().adjusted(8, 0, 0, -3), Qt.AlignLeft | Qt.AlignBottom,
                       "×%d" % int(round(gain)))
        secs = len(self.blocks) * 0.3
        p.drawText(self.rect().adjusted(0, 0, -8, -3), Qt.AlignRight | Qt.AlignBottom,
                   "%.1f s" % secs)

    def _hint(self, p, w, h, text):
        p.setPen(QColor(HELPER))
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
        box.setStyleSheet(
            f"QFrame {{ background: {WHITE}; border: 1px solid #D9D6CE; border-radius: 14px; }}"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 9, 10, 9)
        lay.setSpacing(7)

        top = QHBoxLayout()
        top.setSpacing(5)
        self.lbl_ptt = QLabel("○ 待机")
        self.lbl_ptt.setObjectName("statusPill")
        b_dec = QPushButton("−")
        b_dec.setObjectName("miniStep")
        b_dec.setFixedSize(22, 22)
        b_dec.clicked.connect(lambda: studio._step_pitch(-1))
        self.lbl_pitch = QLabel("+0")
        self.lbl_pitch.setFixedWidth(30)
        self.lbl_pitch.setAlignment(Qt.AlignCenter)
        self.lbl_pitch.setStyleSheet(
            f"color: {INK}; font-family: Consolas; font-size: 11px; font-weight: 600; border: none;"
        )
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
        top.addStretch(1)
        top.addWidget(b_dec)
        top.addWidget(self.lbl_pitch)
        top.addWidget(b_inc)
        top.addSpacing(2)
        top.addWidget(self.btn_toggle)
        top.addWidget(self.btn_expand)
        lay.addLayout(top)

        self.wave_pill = SmoothWavePill(height=34, active_color=GREEN)
        lay.addWidget(self.wave_pill)

        meters = QHBoxLayout()
        meters.setSpacing(8)
        for text, attr, col in (("进", "bar_in", "#78756E"), ("出", "bar_out", GREEN)):
            t = QLabel(text)
            t.setStyleSheet(f"color: {HELPER}; font-size: 10px; border: none;")
            bar = LevelMeterBar(fill_color=col, height=4)
            setattr(self, attr, bar)
            meters.addWidget(t)
            meters.addWidget(bar, 1)
        lay.addLayout(meters)
        outer.addWidget(box)

    def update_audio(self, in_rms, out_rms, running):
        self.bar_in.set_rms(in_rms if running else 0.0)
        self.bar_out.set_rms(out_rms if running else 0.0)
        self.wave_pill.feed_rms(out_rms, running=running)
        if not running:
            self.lbl_ptt.setText("○ 待机")
            self.lbl_ptt.setStyleSheet(
                f"background: {PAPER}; border: 1px solid {LINE}; border-radius: 9px;"
                f" padding: 2px 7px; color: {HELPER}; font-size: 10px; font-weight: 600;"
            )
        elif self.wave_pill.active:
            self.lbl_ptt.setText("● 输出中")
            self.lbl_ptt.setStyleSheet(
                f"background: {GREEN_BG}; border: 1px solid #BBF7D0; border-radius: 9px;"
                f" padding: 2px 7px; color: {GREEN}; font-size: 10px; font-weight: 600;"
            )
        else:
            self.lbl_ptt.setText("○ 可松麦")
            self.lbl_ptt.setStyleSheet(
                f"background: {PAPER}; border: 1px solid {LINE}; border-radius: 9px;"
                f" padding: 2px 7px; color: {SECOND}; font-size: 10px; font-weight: 600;"
            )

    def sync_meta(self, model_name, pitch, running, delay_ms=0):
        self.lbl_pitch.setText("%+d" % int(pitch))
        self.btn_toggle.setText("■" if running else "▶")
        self.btn_toggle.setObjectName("primaryRunning" if running else "primary")
        self.btn_toggle.style().unpolish(self.btn_toggle)
        self.btn_toggle.style().polish(self.btn_toggle)
        self.setToolTip("%s · 延迟 %d ms" % (model_name or "RVC Studio", int(delay_ms)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        super().mouseReleaseEvent(event)


class EngineLoader(QThread):
    ready = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            import rvc_engine

            engine = rvc_engine.VoiceEngine()
            self.ready.emit(engine)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit("%s: %s" % (type(exc).__name__, exc))


class EngineWorker(QThread):
    log = Signal(str)
    ready = Signal()
    failed = Signal(str)

    def __init__(self, engine, values):
        super().__init__()
        self.engine = engine
        self.values = values

    def run(self):
        try:
            self.engine.on_log(self.log.emit)
            if not self.engine.set_values(self.values):
                self.failed.emit("参数校验失败")
                return
            self.engine.start_vc()
            self.ready.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit("%s: %s" % (type(exc).__name__, exc))


DIAG_SCRIPT = """【测试语音 A · 正常语速，约 20 秒】
今天天气不错，我们沿着河边慢慢走。远处有几只白鹭掠过水面，风从树叶间穿过来，带着一点潮湿的草木气味。路边的长椅上坐着一位老人，他正低头把面包撕成小块，喂给脚边的麻雀。

【测试语音 B · 快速说话，约 15 秒】
我刚才在楼下看见一辆蓝色的自行车，车筐里放着一袋面包和两瓶牛奶，骑车的人戴着灰色帽子，拐弯的时候差点撞到路边的栏杆，幸好他及时捏住了刹车。

【测试语音 C · 大小声交替】
（轻声）你听，外面的雨好像停了。
（大声）快看！彩虹从楼后面出来了！
（轻声）我们等一会儿再走吧。
（正常）好，那就再坐五分钟。"""


class F0Canvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = []
        self.setMinimumHeight(180)

    def set_values(self, values):
        self.values = list(values or [])
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#ffffff"))
        p.setPen(QPen(QColor("#d8dde3"), 1))
        for i in range(1, 4):
            y = h * i / 4
            p.drawLine(0, int(y), w, int(y))
        if len(self.values) < 2:
            p.setPen(QColor("#8a97a8"))
            p.drawText(self.rect(), Qt.AlignCenter, "等待 F0 数据…")
            return
        lo = min(self.values)
        hi = max(self.values)
        if hi - lo < 1.0:
            hi = lo + 1.0
        span = hi - lo
        pen = QPen(QColor("#315d93"), 2)
        p.setPen(pen)
        path = QPainterPath()
        n = len(self.values)
        for i, v in enumerate(self.values):
            x = i * (w - 1) / max(1, n - 1)
            y = h - 6 - (v - lo) / span * (h - 12)
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        p.drawPath(path)
        p.setPen(QColor("#5a6b80"))
        p.drawText(6, 14, "%.0f Hz" % hi)
        p.drawText(6, h - 6, "%.0f Hz" % lo)


class DiagnosticsDialog(QDialog):
    def __init__(self, parent, engine):
        super().__init__(parent)
        self.engine = engine
        self.setWindowTitle("音质诊断")
        self.resize(780, 780)
        lay = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(8)
        self.labels = {}
        keys = [
            ("in_peak", "输入峰值"), ("in_rms", "输入 RMS"),
            ("in_clip", "输入削波样本"), ("in_clip_rate", "输入削波率"),
            ("in_silence_ratio", "输入静音比例"),
            ("out_peak", "输出峰值"), ("out_rms", "输出 RMS"),
            ("out_clip", "输出削波样本"), ("out_clip_rate", "输出削波率"),
            ("out_silence_ratio", "输出静音比例"),
            ("f0_valid_ratio", "F0 有效帧比例"), ("f0_frames", "F0 帧数"),
            ("blocks", "采集块数"), ("record_seconds", "录音时长"),
            ("cb_p95_ms", "处理 P95"), ("cb_p99_ms", "处理 P99"),
            ("overflows", "输入溢出"), ("underflows", "输出欠载"),
        ]
        for idx, (key, title) in enumerate(keys):
            k = QLabel(title)
            k.setStyleSheet("color: #5a6b80;")
            v = QLabel("—")
            v.setStyleSheet("color: #0a1f3d; font-weight: 600;")
            grid.addWidget(k, idx // 4, (idx % 4) * 2)
            grid.addWidget(v, idx // 4, (idx % 4) * 2 + 1)
            self.labels[key] = v
        lay.addLayout(grid)
        lay.addWidget(QLabel("F0 曲线"))
        self.f0 = F0Canvas(self)
        lay.addWidget(self.f0, 1)

        lay.addWidget(QLabel("朗读测试文本"))
        self.script_view = QPlainTextEdit()
        self.script_view.setReadOnly(True)
        self.script_view.setPlainText(DIAG_SCRIPT)
        self.script_view.setMaximumHeight(150)
        self.script_view.setStyleSheet(
            "QPlainTextEdit { background: #f7f8fa; border: 1px solid #d8dde3;"
            " border-radius: 8px; padding: 8px; color: #33445c; font-size: 12px; }")
        lay.addWidget(self.script_view)
        hint = QLabel("录制停止后自动保存到：%s" % DIAG_DIR)
        hint.setStyleSheet("color: #5a6b80; font-size: 11px;")
        lay.addWidget(hint)

        row = QHBoxLayout()
        self.btn_rec = QPushButton("开始录制诊断音频")
        self.btn_rec.clicked.connect(self._toggle_recording)
        self.btn_export = QPushButton("导出报告")
        self.btn_export.clicked.connect(self._export_report)
        self.btn_copy = QPushButton("复制文本")
        self.btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(DIAG_SCRIPT))
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        row.addWidget(self.btn_rec)
        row.addWidget(self.btn_export)
        row.addWidget(self.btn_copy)
        row.addStretch(1)
        row.addWidget(btn_close)
        lay.addLayout(row)

        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def refresh(self):
        try:
            snap = self.engine.diagnostics.snapshot()
            st = self.engine.status()
        except Exception:
            return
        for key, label in self.labels.items():
            value = snap.get(key, st.get(key, "—"))
            if isinstance(value, float):
                label.setText("%.4f" % value)
            else:
                label.setText(str(value))
        self.labels["cb_p95_ms"].setText("%.1f ms" % st.get("cb_p95_ms", 0.0))
        self.labels["cb_p99_ms"].setText("%.1f ms" % st.get("cb_p99_ms", 0.0))
        self.labels["overflows"].setText(str(st.get("overflows", 0)))
        self.labels["underflows"].setText(str(st.get("underflows", 0)))
        self.f0.set_values(snap.get("f0_curve") or [])
        if snap.get("recording"):
            self.btn_rec.setText("停止录制（%.1f s）" % snap.get("record_seconds", 0.0))
        else:
            self.btn_rec.setText("开始录制诊断音频")

    def _report_extra(self):
        cfg = self.engine.cfg
        return {
            "f0method": cfg.f0method,
            "index_rate": cfg.index_rate,
            "pitch": cfg.pitch,
            "formant": cfg.formant,
            "input_nr": cfg.I_noise_reduce,
            "output_nr": cfg.O_noise_reduce,
            "model": os.path.basename(cfg.pth_path),
            "index": os.path.basename(cfg.index_path) if cfg.index_path else "",
            "block_time": cfg.block_time,
            "crossfade_time": cfg.crossfade_time,
            "extra_time": cfg.extra_time,
            "threhold": cfg.threhold,
            "rms_mix_rate": cfg.rms_mix_rate,
            "input_gain": getattr(self.engine, "input_gain", 1.0),
            "output_gain": getattr(self.engine, "output_gain", 1.0),
            "deesser": getattr(self.engine, "deesser_amount", 0.0),
            "eq_high_db": getattr(self.engine, "eq_high_db", 0.0),
            "voice_sim": getattr(self.engine, "voice_sim", 0.0),
            "hostapi": cfg.sg_hostapi,
            "sr_type": cfg.sr_type,
        }

    def _toggle_recording(self):
        running = False
        try:
            running = bool(self.engine.status().get("running"))
        except Exception:
            pass
        if not running and not self.engine.diagnostics.snapshot().get("recording"):
            QMessageBox.information(
                self, "音质诊断",
                "请先在主界面点「开始音频转换」，确认输入设备有声音后再开始录制。")
            return
        if self.engine.diagnostics.snapshot().get("recording"):
            self.engine.diagnostics.stop_recording()
            try:
                os.makedirs(DIAG_DIR, exist_ok=True)
            except OSError as exc:
                QMessageBox.warning(self, "诊断", "无法创建诊断目录：%s" % exc)
                return
            cfg = self.engine.cfg
            stamp = time.strftime("%Y%m%d_%H%M%S")
            tag = "%s_nr%d%d_idx%03d" % (
                cfg.f0method,
                1 if cfg.I_noise_reduce else 0,
                1 if cfg.O_noise_reduce else 0,
                int(round(float(cfg.index_rate) * 100)))
            base = os.path.join(DIAG_DIR, "diag_%s_%s" % (stamp, tag))
            ok = self.engine.diagnostics.save_recording(base + ".wav")
            if ok:
                try:
                    self.engine.diagnostics.export_report(
                        base + ".json", self._report_extra())
                except Exception:
                    pass
                QMessageBox.information(
                    self, "诊断",
                    "已自动保存：\nWAV  %s\nJSON %s" % (base + ".wav", base + ".json"))
            else:
                QMessageBox.warning(
                    self, "诊断",
                    "录制期间没有收到音频数据。\n\n"
                    "请确认：\n"
                    "1. 已在主界面开始音频转换\n"
                    "2. 采集块数在增加\n"
                    "3. 输入设备有声音")
        else:
            self.engine.diagnostics.start_recording(60)
            self.refresh()

    def _export_report(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出诊断报告", os.path.join(tempfile.gettempdir(), "rvc_diag.json"),
            "JSON (*.json)")
        if not path:
            return
        try:
            self.engine.diagnostics.export_report(path, self._report_extra())
            QMessageBox.information(self, "诊断", "已导出：\n%s" % path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导出失败", str(exc))

    def closeEvent(self, event):
        self.timer.stop()
        try:
            self.engine.diagnostics.stop_recording()
        except Exception:
            pass
        super().closeEvent(event)


class Studio(QMainWindow):
    engine_error = Signal(str, bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RVC Studio v2.9.0")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.resize(1004, 694)
        self.setMinimumSize(900, 610)
        self._drag_pos = None
        self.running = False
        self.engine = None
        self.worker = None
        self.sliders = {}
        self.value_edits = {}
        self.model_presets = {}
        self.pinned_models = []
        self.model_aliases = {}
        self._all_models = []
        self._current_model = ""
        self._preset_guard = False
        self._last_scope_seq = -1
        self._in_rms_q = []
        self._out_rms_q = []
        self._last_delay_ms = 0

        root = QWidget()
        root.setObjectName("winRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(0)

        shell_frame = QFrame()
        shell_frame.setObjectName("appShell")
        shadow = QGraphicsDropShadowEffect(shell_frame)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 5)
        shadow.setColor(QColor(24, 24, 27, 42))
        shell_frame.setGraphicsEffect(shadow)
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
        self.pages.addWidget(self._page_device())
        self.pages.addWidget(self._page_perf())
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
        self.wave_timer.setInterval(50)
        self.wave_timer.timeout.connect(self._poll_wave)
        self.refresh_devices()
        self._load_settings()
        self._sync_mini_meta()

        self.engine_error.connect(self._handle_engine_error)
        self.btn_start.setEnabled(False)
        self.append_log("正在加载音频引擎…（首次约 5–10 秒）")
        self.engine_loader = EngineLoader(self)
        self.engine_loader.ready.connect(self._on_engine_ready)
        self.engine_loader.failed.connect(self._on_engine_failed)
        self.engine_loader.start()

    def _on_engine_ready(self, engine):
        self.engine = engine
        engine.on_log(self.append_log)
        engine.on_error(self._on_engine_error)
        self.btn_start.setEnabled(True)
        self.append_log("引擎就绪")

    def _on_engine_failed(self, message):
        self.append_log("引擎加载失败：%s" % message)
        QMessageBox.critical(self, "引擎加载失败", message)

    def _on_engine_error(self, message, is_cuda):
        # 引擎的声卡回调在 PortAudio 线程里触发，用信号切回界面线程
        self.engine_error.emit(str(message), bool(is_cuda))

    def _handle_engine_error(self, message, is_cuda):
        self.running = False
        self.status_timer.stop()
        self.wave_timer.stop()
        self._apply_run_ui(False, "●  已停止")
        self.append_log("音频回调异常：%s" % message)
        crash_log = os.path.join(RVC_DIR, "logs", "realtime_crash.log")
        self.append_log("详细堆栈：%s" % crash_log)
        if is_cuda:
            QMessageBox.critical(
                self, "GPU 出错（音频已自动停止）",
                "声卡回调里检测到 CUDA 错误：%s\n\n"
                "GPU 上下文已经失效，本进程无法继续推理。\n"
                "请完全关闭 RVC Studio 再重新打开（不要只点开始）。\n\n"
                "完整堆栈已写入：\n%s\n\n"
                "如果反复出现，可用 go-rvc-studio-qt-safe.bat 启动（关闭 CUDA Graph）做对照排查。"
                % (message, crash_log))
        else:
            QMessageBox.warning(
                self, "音频已停止",
                "声卡回调异常：%s\n\n已自动停止音频。可以先直接重新点击“开始变声”。\n"
                "完整堆栈已写入：\n%s" % (message, crash_log))

    def _build_titlebar(self):
        bar = QWidget()
        bar.setFixedHeight(34)
        bar.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 6, 12, 0)
        lay.setSpacing(4)
        self.lbl_page_title = QLabel("主控台")
        self.lbl_page_title.setStyleSheet(f"color: {HELPER}; font-size: 11px; font-weight: 600;")
        lay.addWidget(self.lbl_page_title)
        lay.addStretch(1)
        b_min = QPushButton("−")
        b_min.setObjectName("winCtrl")
        b_min.setFixedSize(28, 24)
        b_min.setCursor(Qt.PointingHandCursor)
        b_min.setToolTip("最小化")
        b_min.clicked.connect(self.showMinimized)
        b_cls = QPushButton("×")
        b_cls.setObjectName("winClose")
        b_cls.setFixedSize(28, 24)
        b_cls.setCursor(Qt.PointingHandCursor)
        b_cls.setToolTip("关闭")
        b_cls.clicked.connect(self.close)
        lay.addWidget(b_min)
        lay.addWidget(b_cls)
        return bar

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() <= 68:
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
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(12)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        ico = QLabel()
        ico.setPixmap(make_app_icon().pixmap(30, 30))
        ico.setFixedSize(30, 30)
        brand = QVBoxLayout()
        brand.setSpacing(1)
        t = QLabel("RVC Studio")
        t.setStyleSheet(f"color: {INK}; font-size: 16px; font-weight: 700;")
        s = QLabel("Voice Workbench · v2.9")
        s.setStyleSheet(f"color: {HELPER}; font-size: 11px;")
        brand.addWidget(t)
        brand.addWidget(s)
        brand_row.addWidget(ico)
        brand_row.addLayout(brand, 1)
        lay.addLayout(brand_row)

        self.btn_start = QPushButton("▶  开始变声")
        self.btn_start.setObjectName("primary")
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self._toggle_running)
        lay.addWidget(self.btn_start)

        nav_box = QVBoxLayout()
        nav_box.setSpacing(3)
        self.nav_buttons = []
        for idx, text in enumerate(("主控台", "音频设备", "性能与诊断")):
            b = QPushButton(text)
            b.setObjectName("navBtn")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, i=idx: self._switch_page(i))
            nav_box.addWidget(b)
            self.nav_buttons.append(b)
        lay.addLayout(nav_box)

        div = QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet(f"background: {LINE};")
        lay.addWidget(div)

        mhead = QHBoxLayout()
        mhead.setSpacing(4)
        mlab = QLabel("模型")
        mlab.setStyleSheet(f"color: {HELPER}; font-size: 11px; font-weight: 600;")
        self.btn_pin_cur = QPushButton("★")
        self.btn_pin_cur.setObjectName("ghost")
        self.btn_pin_cur.setFixedSize(24, 22)
        self.btn_pin_cur.setStyleSheet("padding: 0; font-size: 11px;")
        self.btn_pin_cur.setToolTip("置顶 / 取消置顶当前模型")
        self.btn_pin_cur.clicked.connect(lambda: self._toggle_pin_model(self.pth_combo.currentText()))
        btn_pth = QPushButton("浏览")
        btn_pth.setObjectName("ghost")
        btn_pth.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        btn_pth.clicked.connect(self._browse_pth)
        mhead.addWidget(mlab)
        mhead.addStretch(1)
        mhead.addWidget(self.btn_pin_cur)
        mhead.addWidget(btn_pth)
        lay.addLayout(mhead)

        self.model_search = QLineEdit()
        self.model_search.setObjectName("modelSearch")
        self.model_search.setPlaceholderText("搜索模型或别名…")
        self.model_search.setClearButtonEnabled(True)
        self.model_search.textChanged.connect(lambda _t: self._rebuild_model_list())
        lay.addWidget(self.model_search)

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
        lay.addWidget(self.model_list, 1)

        self.chk_ckpt = QCheckBox("显示训练检查点")
        self.chk_ckpt.setStyleSheet(f"color: {HELPER}; font-size: 11px;")
        self.chk_ckpt.toggled.connect(lambda _v: self._fill_models())
        lay.addWidget(self.chk_ckpt)

        self.btn_mini = QPushButton("↙  Mini 置顶小条")
        self.btn_mini.setObjectName("ghost")
        self.btn_mini.setCursor(Qt.PointingHandCursor)
        self.btn_mini.clicked.connect(self._enter_mini_mode)
        lay.addWidget(self.btn_mini)

        self.lbl_side_stat = QLabel("待机 · 延迟 0 ms · 溢出 0")
        self.lbl_side_stat.setStyleSheet(
            f"color: {HELPER}; font-family: Consolas; font-size: 11px; padding-left: 2px;"
        )
        lay.addWidget(self.lbl_side_stat)
        return side

    def _switch_page(self, index):
        self.pages.setCurrentIndex(index)
        titles = ("主控台", "音频设备与路由", "性能与音质诊断")
        if hasattr(self, "lbl_page_title") and 0 <= index < len(titles):
            self.lbl_page_title.setText(titles[index])
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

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

    def _show_model_menu(self, pos):
        item = self.model_list.itemAt(pos)
        if item is None:
            return
        fname = item.data(Qt.UserRole)
        if not fname:
            return
        menu = QMenu(self)
        pinned = fname in self.pinned_models
        act_pin = menu.addAction("☆  取消置顶常用" if pinned else "★  置顶到常用")
        act_ren = menu.addAction("✎  设置显示昵称…")
        act_rst = menu.addAction("↺  恢复默认名称") if fname in self.model_aliases else None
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

    def _rebuild_model_list(self):
        if not hasattr(self, "model_list"):
            return
        q = (self.model_search.text() if hasattr(self, "model_search") else "").strip().lower()
        all_names = list(self._all_models)
        cur = self.pth_combo.currentText()
        if cur and cur not in all_names:
            all_names.append(cur)

        def matches(fn):
            if not q:
                return True
            disp = self._model_display_name(fn).lower()
            return q in fn.lower() or q in disp

        pinned = [m for m in self.pinned_models if m in all_names and matches(m)]
        others = [m for m in all_names if m not in pinned and matches(m)]

        self.model_list.blockSignals(True)
        self.model_list.clear()

        def add_sep(label):
            sep = QListWidgetItem(label)
            sep.setFlags(Qt.NoItemFlags)
            self.model_list.addItem(sep)

        def add_model(fn, star=False):
            disp = self._model_display_name(fn)
            it = QListWidgetItem(("★  " if star else "") + disp)
            it.setData(Qt.UserRole, fn)
            it.setToolTip("%s\n右键：置顶常用 / 改昵称" % fn)
            self.model_list.addItem(it)

        if pinned:
            add_sep("常用置顶")
            for m in pinned:
                add_model(m, star=True)
            if others:
                add_sep("全部模型")
        for m in others:
            add_model(m, star=False)
        self.model_list.blockSignals(False)
        self._sync_model_list_selection(cur)
        self._update_pin_button(cur)

    def _update_pin_button(self, fname):
        if not hasattr(self, "btn_pin_cur"):
            return
        pinned = bool(fname and fname in self.pinned_models)
        self.btn_pin_cur.setText("★" if pinned else "☆")
        self.btn_pin_cur.setStyleSheet(
            f"padding: 0; font-size: 12px; color: {AMBER if pinned else HELPER};"
        )

    def _browse_pth(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 .pth 模型", WEIGHTS_DIR, "RVC 模型 (*.pth)")
        if not path:
            return
        path = os.path.normpath(path)
        name = os.path.basename(path) if path.startswith(os.path.normpath(WEIGHTS_DIR)) else path
        if self.pth_combo.findText(name) < 0:
            self.pth_combo.addItem(name)
            if name not in self._all_models:
                self._all_models.append(name)
            self._rebuild_model_list()
        self.pth_combo.setCurrentText(name)

    def _browse_index(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 .index 索引", LOGS_DIR, "索引 (*.index)")
        if not path:
            return
        path = os.path.normpath(path)
        root = os.path.normpath(RVC_DIR)
        name = os.path.relpath(path, root).replace("\\", "/") if path.startswith(root) else path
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
        weights = sorted(os.path.basename(p) for p in glob.glob(os.path.join(WEIGHTS_DIR, "*.pth")))
        if not self.chk_ckpt.isChecked():
            weights = [w for w in weights if not re.search(r"_e\d+_s\d+\.pth$", w)]
        self._all_models = list(weights)
        current = self.pth_combo.currentText()
        self.pth_combo.blockSignals(True)
        self.pth_combo.clear()
        self.pth_combo.addItems(weights)
        if current in weights:
            self.pth_combo.setCurrentText(current)
        elif weights:
            self.pth_combo.setCurrentIndex(0)
        self.pth_combo.blockSignals(False)
        self._rebuild_model_list()

        cur_idx = self.index_combo.currentText()
        idx_paths = (
            glob.glob(os.path.join(RVC_DIR, "assets", "indices", "*.index"))
            + glob.glob(os.path.join(LOGS_DIR, "*", "added_*.index"))
        )
        indexes = sorted({
            os.path.relpath(p, RVC_DIR).replace("\\", "/")
            for p in idx_paths
            if "trained_" not in os.path.basename(p).lower()
        })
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
        exp = re.sub(r"_e\d+_s\d+$", "", stem)
        if not exp:
            return "（不使用索引）"
        best = None
        for i in range(1, self.index_combo.count()):
            item = self.index_combo.itemText(i)
            low = item.lower()
            base = os.path.basename(low)
            matched = (
                base.startswith(exp + "_added_")
                or base == exp + ".index"
                or ("/" + exp + "/added_") in low
                or ("_" + exp + "_v2.index") in base
                or ("_" + exp + "_v1.index") in base
            )
            if matched:
                score = (0 if low.startswith("assets/indices/") else 1, low)
                if best is None or score < best[0]:
                    best = (score, item)
        return best[1] if best else "（不使用索引）"

    def _on_index_changed(self, idx_text):
        if hasattr(self, "stat_index"):
            self.stat_index.setText("关闭" if idx_text in ("", "（不使用索引）") else "已启用")

    def _on_model_changed(self, name):
        old = getattr(self, "_current_model", "")
        switched = bool(old and old != name)
        if switched and not self._preset_guard:
            self._capture_preset(old)
        self._current_model = name or ""
        if switched and not self._preset_guard and hasattr(self, "index_combo"):
            matched = self._find_matching_index(name)
            self.index_combo.blockSignals(True)
            self.index_combo.setCurrentText(matched)
            self.index_combo.blockSignals(False)
        if name and not self._preset_guard:
            self._apply_preset(name)
        if hasattr(self, "lbl_hero_model"):
            disp = self._model_display_name(name)
            self.lbl_hero_model.setText(disp)
            self.lbl_hero_model.setToolTip(name or "")
        if hasattr(self, "stat_model"):
            self.stat_model.setText(name or "—")
        self._sync_model_list_selection(name)
        self._update_pin_button(name)
        self._on_index_changed(self.index_combo.currentText() if hasattr(self, "index_combo") else "")
        self._sync_mini_meta()

    def _page_device(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(20, 8, 20, 14)
        lay.setSpacing(14)

        f, card_lay = card("音频设备与路由", "配好后自动记住，平时无需频繁切换")
        self.host_combo = QComboBox()
        self.host_combo.currentIndexChanged.connect(lambda _i: self._fill_devices())
        row0 = QHBoxLayout()
        row0.setSpacing(14)
        row0.addLayout(field_row("设备类型", self.host_combo), 1)
        self.chk_wasapi = QCheckBox("独占 WASAPI 设备")
        row0.addWidget(self.chk_wasapi)
        card_lay.addLayout(row0)

        self.in_combo = QComboBox()
        self.out_combo = QComboBox()
        for cb in (self.in_combo, self.out_combo):
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(16)
        card_lay.addLayout(field_row("输入设备", self.in_combo))
        card_lay.addLayout(field_row("输出设备", self.out_combo))

        row = QHBoxLayout()
        row.setSpacing(14)
        b = QPushButton("重载设备列表")
        b.setObjectName("ghost")
        b.clicked.connect(self.refresh_devices)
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
        card_lay.addLayout(row)
        lay.addWidget(f)

        tip, tlay = card("路由与收音建议")
        tlab = QLabel(
            "· 推荐接口：WASAPI（非独占）通常比 MME 延迟低 60–100 ms\n"
            "· 输出目标：Voicemeeter Input / CABLE Input → 游戏麦克风选择对应虚拟麦\n"
            "· 收音建议：嘴离麦 10–15 cm，配合主控台「输入增益」与「响应阈值」稳住电平"
        )
        tlab.setStyleSheet(f"color: {SECOND}; line-height: 1.6;")
        tlay.addWidget(tlab)
        lay.addWidget(tip)
        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def refresh_devices(self):
        import sounddevice as sd

        apis = sd.query_hostapis()
        cur = self.host_combo.currentText()
        self.host_combo.blockSignals(True)
        self.host_combo.clear()
        self.host_combo.addItems([a["name"] for a in apis])
        mme = next((i for i in range(self.host_combo.count())
                    if self.host_combo.itemText(i).upper() == "MME"), -1)
        if cur:
            self.host_combo.setCurrentText(cur)
        elif mme >= 0:
            self.host_combo.setCurrentIndex(mme)
        self.host_combo.blockSignals(False)
        self._fill_devices()
        self._fill_models()

    def _fill_devices(self):
        import sounddevice as sd

        apis = sd.query_hostapis()
        idx = self.host_combo.currentIndex()
        if idx < 0 or idx >= len(apis):
            return
        api = apis[idx]
        devs = sd.query_devices()
        ins, outs = [], []
        for di in api.get("devices", []):
            d = devs[di]
            if d["max_input_channels"] > 0:
                ins.append(d["name"])
            if d["max_output_channels"] > 0:
                outs.append(d["name"])

        def pick(combo, items, prefer):
            cur = combo.currentText()
            combo.clear()
            combo.addItems(items)
            if cur in items:
                combo.setCurrentText(cur)
            else:
                hit = next((n for n in items if prefer in n), None)
                combo.setCurrentText(hit or (items[0] if items else ""))

        pick(self.in_combo, ins, "麦克风")
        if self.in_combo.currentText() not in ins:
            pick(self.in_combo, ins, "Microphone")
        pick(self.out_combo, outs, "Voicemeeter Input")
        try:
            sr = int(sd.query_devices(kind="input").get("default_samplerate", 0))
        except Exception:
            sr = int(api.get("default_samplerate", 0) or 0)
        self.lbl_sr.setText("采样率: %s Hz" % (sr or "—"))

    def _metric_tile(self, title, val="—"):
        box = QFrame()
        box.setObjectName("subTile")
        bl = QVBoxLayout(box)
        bl.setContentsMargins(12, 9, 12, 9)
        bl.setSpacing(2)
        k = QLabel(title)
        k.setObjectName("hint")
        v = QLabel(val)
        v.setStyleSheet(f"color: {INK}; font-family: Consolas; font-size: 14px; font-weight: 600;")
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

        c_buf, l_buf = card("缓冲与降噪", "调整缓冲后需重启音频生效")
        gb = QGridLayout()
        gb.setHorizontalSpacing(22)
        gb.setVerticalSpacing(12)
        gb.addWidget(self.slider_tile("block_time", "采样长度", 2, 150, 30, lambda v: "%.2f" % (v / 100), " s"), 0, 0)
        gb.addWidget(self.slider_tile("crossfade_length", "淡入淡出", 1, 15, 4, lambda v: "%.2f" % (v / 100), " s"), 0, 1)
        gb.addWidget(self.slider_tile("extra_time", "额外推理", 5, 500, 250, lambda v: "%.2f" % (v / 100), " s"), 0, 2)
        l_buf.addLayout(gb)

        nr_row = QHBoxLayout()
        nr_row.setSpacing(18)
        self.chk_in_nr = QCheckBox("输入降噪 (TorchGate)")
        self.chk_out_nr = QCheckBox("输出降噪 (TorchGate)")
        self.lbl_restart = QLabel("缓冲参数已修改，重启音频后生效")
        self.lbl_restart.setStyleSheet(f"color: {AMBER}; font-size: 11px; font-weight: 600;")
        self.lbl_restart.setVisible(False)
        nr_row.addWidget(self.chk_in_nr)
        nr_row.addWidget(self.chk_out_nr)
        nr_row.addStretch(1)
        nr_row.addWidget(self.lbl_restart)
        l_buf.addLayout(nr_row)
        lay.addWidget(c_buf)

        c_stat, l_stat = card("实时性能与音质诊断")
        self.btn_diag = QPushButton("打开音质诊断（双声道录制 / F0）")
        self.btn_diag.setObjectName("ghost")
        self.btn_diag.setCursor(Qt.PointingHandCursor)
        self.btn_diag.clicked.connect(self._open_diagnostics)
        c_stat._head_layout.addWidget(self.btn_diag)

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
            ("stat_index", "索引状态", "关闭"),
        ]
        for idx, (attr, title, init_v) in enumerate(specs):
            tile, vlab = self._metric_tile(title, init_v)
            setattr(self, attr, vlab)
            mg.addWidget(tile, idx // 4, idx % 4)
        l_stat.addLayout(mg)
        lay.addWidget(c_stat)

        c_log, l_log = card("运行日志")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(130)
        l_log.addWidget(self.log_view)
        lay.addWidget(c_log, 1)
        scroll.setWidget(inner)
        return scroll

    def slider_tile(self, key, label, lo, hi, val, fmt, suffix="", bipolar=False):
        box = QWidget()
        box.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        lab = QLabel(label)
        lab.setObjectName("fieldLabel")
        s = DesignSlider(lo, hi, val, bipolar=bipolar)
        s.valueChanged.connect(lambda v, k=key: self._on_slider(k, v))
        value = QLineEdit(fmt(val) + suffix)
        value.setObjectName("valueEdit")
        value.setFixedWidth(64)
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value.setFrame(False)
        s.valueChanged.connect(lambda v, lv=value, f=fmt, sf=suffix: lv.setText(f(v) + sf))

        def _apply_text(k=key, sl=s, f=fmt, sf=suffix, lo=lo, hi=hi):
            import re as _re
            txt = value.text().replace(sf, "")
            m = _re.search(r"[-+]?\d*\.?\d+", txt)
            if not m:
                value.setText(f(sl.value()) + sf)
                return
            num = float(m.group())
            scale = {"formant": 100.0, "index_rate": 100.0, "rms_mix_rate": 100.0,
                     "deess": 100.0, "block_time": 100.0,
                     "crossfade_length": 100.0, "extra_time": 100.0}.get(k, 1.0)
            raw = max(lo, min(hi, int(round(num * scale))))
            if raw != sl.value():
                sl.setValue(raw)
            value.setText(f(sl.value()) + sf)

        value.editingFinished.connect(_apply_text)
        value.returnPressed.connect(_apply_text)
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
        self.lbl_hero_model = QLabel("未选择模型")
        self.lbl_hero_model.setStyleSheet(f"color: {INK}; font-size: 14px; font-weight: 700;")
        self.chip_status = QLabel("● 待机")
        self.chip_status.setObjectName("statusPill")
        self.lbl_hero_ptt = QLabel("○ 可松麦")
        self.lbl_hero_ptt.setObjectName("statusPill")
        title_row.addWidget(self.lbl_hero_model)
        title_row.addWidget(self.chip_status)
        title_row.addWidget(self.lbl_hero_ptt)
        title_row.addStretch(1)
        self.lbl_preset = QLabel("参数预设：自动保存")
        self.lbl_preset.setObjectName("sectionHint")
        info.addLayout(title_row)
        info.addWidget(self.lbl_preset)
        h_top.addLayout(info, 1)

        self.hero_wave_pill = SmoothWavePill(height=38, active_color=GREEN)
        self.hero_wave_pill.setFixedWidth(185)
        h_top.addWidget(self.hero_wave_pill)

        self.rb_vc = QPushButton("变声")
        self.rb_monitor = QPushButton("监听")
        self.grp_route = QButtonGroup(self)
        self.grp_route.setExclusive(True)
        self.grp_route.addButton(self.rb_vc)
        self.grp_route.addButton(self.rb_monitor)
        self.rb_vc.setChecked(True)
        self.rb_monitor.toggled.connect(lambda on: self._set_function("im") if on else None)
        self.rb_vc.toggled.connect(lambda on: self._set_function("vc") if on else None)
        h_top.addWidget(make_seg_bar((self.rb_vc, self.rb_monitor)))
        hl.addLayout(h_top)

        h_idx = QHBoxLayout()
        h_idx.setSpacing(8)
        idx_lab = QLabel("索引")
        idx_lab.setObjectName("sectionHint")
        self.index_combo = QComboBox()
        self.index_combo.setEditable(True)
        self.index_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.index_combo.setMinimumContentsLength(14)
        self.index_combo.currentTextChanged.connect(self._on_index_changed)
        btn_idx = QPushButton("浏览")
        btn_idx.setObjectName("ghost")
        btn_idx.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_idx.clicked.connect(self._browse_index)
        self.chk_scope = QCheckBox("展开详细波形")
        self.chk_scope.setStyleSheet(f"color: {SECOND}; font-size: 11px;")
        self.chk_scope.toggled.connect(self._on_scope_toggled)
        h_idx.addWidget(idx_lab)
        h_idx.addWidget(self.index_combo, 1)
        h_idx.addWidget(btn_idx)
        h_idx.addSpacing(8)
        h_idx.addWidget(self.chk_scope)
        hl.addLayout(h_idx)

        self.wave_panel = QWidget()
        self.wave_panel.setVisible(False)
        wp = QHBoxLayout(self.wave_panel)
        wp.setContentsMargins(0, 4, 0, 0)
        wp.setSpacing(12)
        self.wave_out = WaveformWidget(INK)
        self.wave_in = WaveformWidget(GREEN)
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
        self.grp_f0 = QButtonGroup(self)
        self.grp_f0.setExclusive(True)
        for rb in (self.rb_pm, self.rb_rmvpe, self.rb_fcpe):
            self.grp_f0.addButton(rb)
        self.rb_rmvpe.setChecked(True)
        c1._head_layout.addWidget(QLabel("音高算法"))
        c1._head_layout.addWidget(make_seg_bar((self.rb_pm, self.rb_rmvpe, self.rb_fcpe)))

        g1 = QGridLayout()
        g1.setHorizontalSpacing(26)
        g1.setVerticalSpacing(14)
        g1.addWidget(self.slider_tile("pitch", "音调 (Pitch)", -24, 24, 13, lambda v: "%+d" % v, " st", True), 0, 0)
        g1.addWidget(self.slider_tile("formant", "声线粗细 (Formant)", -600, 600, 10, lambda v: "%+.2f" % (v / 100), "", True), 0, 1)
        g1.addWidget(self.slider_tile("index_rate", "检索占比 (Index)", 0, 100, 0, lambda v: "%.2f" % (v / 100)), 1, 0)
        g1.addWidget(self.slider_tile("rms_mix_rate", "响度融合 (RMS)", 0, 100, 26, lambda v: "%.2f" % (v / 100)), 1, 1)
        l1.addLayout(g1)
        lay.addWidget(c1)

        # 3) 声音修饰与电平 2x3 + IN/OUT 电平条
        c2, l2 = card("声音修饰与电平")
        self.bar_in = LevelMeterBar(fill_color="#78756E", height=6)
        self.bar_in.setFixedWidth(74)
        self.bar_out = LevelMeterBar(fill_color=GREEN, height=6)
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

    def _capture_preset(self, name):
        if not name:
            return
        self.model_presets[name] = {k: s.value() for k, s in self.sliders.items()}

    def _apply_preset(self, name):
        preset = self.model_presets.get(name)
        if not preset:
            self._update_preset_label(False)
            return
        self._preset_guard = True
        try:
            for k, v in preset.items():
                s = self.sliders.get(k)
                if s is not None:
                    s.setValue(int(v))
        finally:
            self._preset_guard = False
        self._update_preset_label(True)

    def _remember_preset(self):
        if getattr(self, "_preset_guard", False):
            return
        name = getattr(self, "_current_model", "")
        if not name:
            return
        self.model_presets[name] = {k: s.value() for k, s in self.sliders.items()}
        self._update_preset_label(True)

    def _update_preset_label(self, saved):
        if not hasattr(self, "lbl_preset"):
            return
        name = getattr(self, "_current_model", "")
        if not name:
            self.lbl_preset.setText("参数预设：自动保存")
        elif saved:
            self.lbl_preset.setText("参数预设：已保存 %d 项（切换模型自动恢复）" % len(self.model_presets.get(name, {})))
        else:
            self.lbl_preset.setText("参数预设：无，调整任意参数后自动保存")

    def _on_slider(self, key, raw):
        self._remember_preset()
        if key == "voice_sim":
            if self.engine is not None:
                self.engine.set_voice_sim(raw / 100.0)
            return
        if key == "eq_high":
            if self.engine is not None:
                self.engine.set_eq_high(raw)
            return
        if self.engine is not None and key in ("input_gain", "output_gain"):
            self.engine.set_gain(
                self.sliders["input_gain"].value() / 100.0,
                self.sliders["output_gain"].value() / 100.0,
            )
        if key == "pitch":
            self._sync_mini_meta()
        if not self.running:
            return
        if key in BUFFER_KEYS:
            self.lbl_restart.setVisible(True)
            return
        scale = {"formant": 100.0, "index_rate": 100.0, "rms_mix_rate": 100.0,
                 "deess": 100.0, "block_time": 100.0, "crossfade_length": 100.0,
                 "extra_time": 100.0}.get(key)
        if scale:
            raw = raw / scale
        try:
            self.engine._apply_slider(key, raw)
        except Exception:
            pass

    def _on_scope_toggled(self, checked):
        on = bool(checked)
        self.wave_panel.setVisible(on)
        self.wave_out.enabled = on
        self.wave_in.enabled = on
        if self.engine is not None:
            self.engine.set_scope(on or (hasattr(self, "mini_bar") and self.mini_bar.isVisible()))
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

    def _poll_wave(self):
        if self.engine is None or not self.running:
            return
        try:
            seq = int(getattr(self.engine, "scope_seq", 0))
            if seq != self._last_scope_seq:
                self._last_scope_seq = seq
                out, inp = self.engine.get_scope()
                if out is not None:
                    self._out_rms_q = self._slice_rms(out, 6)
                    if self.wave_out.enabled:
                        self.wave_out.push(out)
                if inp is not None:
                    self._in_rms_q = self._slice_rms(inp, 6)
                    if self.wave_in.enabled:
                        self.wave_in.push(inp)
            in_rms = self._in_rms_q.pop(0) if self._in_rms_q else float(
                getattr(self.engine.diagnostics, "in_rms_last", 0.0)
            )
            out_rms = self._out_rms_q.pop(0) if self._out_rms_q else float(
                getattr(self.engine.diagnostics, "out_rms_last", 0.0)
            )
            self.bar_in.set_rms(in_rms)
            self.bar_out.set_rms(out_rms)
            self.hero_wave_pill.feed_rms(out_rms, running=True)
            if self.hero_wave_pill.active:
                self.lbl_hero_ptt.setText("● 正在输出")
                self.lbl_hero_ptt.setStyleSheet(
                    f"background: {GREEN_BG}; border: 1px solid #BBF7D0; border-radius: 11px;"
                    f" padding: 3px 10px; color: {GREEN}; font-size: 11px; font-weight: 600;"
                )
            else:
                self.lbl_hero_ptt.setText("○ 可松麦")
                self.lbl_hero_ptt.setStyleSheet(
                    f"background: {PAPER}; border: 1px solid {LINE}; border-radius: 11px;"
                    f" padding: 3px 10px; color: {SECOND}; font-size: 11px; font-weight: 600;"
                )
            if self.mini_bar.isVisible():
                self.mini_bar.update_audio(in_rms, out_rms, True)
        except Exception:
            return

    def _set_function(self, fn):
        if self.engine is not None:
            self.engine.set_function(fn)
        self.append_log("音频路由：%s" % ("输入监听" if fn == "im" else "输出变声"))

    def _toggle_running(self):
        if self.running:
            self.stop_engine()
        else:
            self.start_engine()

    def _step_pitch(self, delta):
        s = self.sliders.get("pitch")
        if s is not None:
            s.setValue(max(s.minimum(), min(s.maximum(), s.value() + int(delta))))

    def _enter_mini_mode(self):
        self._sync_mini_meta()
        if self.engine is not None:
            self.engine.set_scope(True)
        self.hide()
        self.mini_bar.show()
        self.mini_bar.raise_()
        if not self.running:
            self.mini_bar.update_audio(0.0, 0.0, False)

    def _exit_mini_mode(self):
        self.mini_bar.hide()
        if self.engine is not None and not self.chk_scope.isChecked():
            self.engine.set_scope(True)
        self.show()
        self.raise_()
        self.activateWindow()

    def _sync_mini_meta(self):
        if not hasattr(self, "mini_bar"):
            return
        pitch = self.sliders["pitch"].value() if "pitch" in self.sliders else 0
        self.mini_bar.sync_meta(
            self.pth_combo.currentText(), pitch, self.running, self._last_delay_ms
        )

    def _apply_run_ui(self, running, status_text=None):
        self.btn_start.setEnabled(self.engine is not None)
        self.btn_start.setText("■  停止变声" if running else "▶  开始变声")
        self.btn_start.setObjectName("primaryRunning" if running else "primary")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        if running:
            self.chip_status.setText(status_text or "● 运行中")
            self.chip_status.setStyleSheet(
                f"background: {GREEN_BG}; border: 1px solid #BBF7D0; border-radius: 11px;"
                f" padding: 3px 10px; color: {GREEN}; font-size: 11px; font-weight: 600;"
            )
        else:
            self.chip_status.setText(status_text or "● 待机")
            self.chip_status.setStyleSheet(
                f"background: {PAPER}; border: 1px solid {LINE}; border-radius: 11px;"
                f" padding: 3px 10px; color: {SECOND}; font-size: 11px; font-weight: 600;"
            )
            self.lbl_hero_ptt.setText("○ 待机")
            self.lbl_hero_ptt.setStyleSheet(
                f"background: {PAPER}; border: 1px solid {LINE}; border-radius: 11px;"
                f" padding: 3px 10px; color: {HELPER}; font-size: 11px; font-weight: 600;"
            )
            self.hero_wave_pill.clear()
            self.bar_in.clear()
            self.bar_out.clear()
            if hasattr(self, "mini_bar"):
                self.mini_bar.update_audio(0.0, 0.0, False)
        self._sync_mini_meta()

    # ---------- engine ----------
    def _ensure_engine(self):
        return self.engine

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
        name = self.pth_combo.currentText().strip()
        if not name:
            return ""
        return name if os.path.isabs(name) else os.path.join(WEIGHTS_DIR, name)

    def _abs_index(self):
        name = self.index_combo.currentText().strip()
        if name in ("", "（不使用索引）"):
            return ""
        return name if os.path.isabs(name) else os.path.join(RVC_DIR, name.replace("/", os.sep))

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
            return

        self.model_presets = data.get("model_presets") or {}
        self.pinned_models = list(data.get("pinned_models") or [])
        self.model_aliases = dict(data.get("model_aliases") or {})
        self._rebuild_model_list()

        def set_combo(combo, value, editable):
            if not value:
                return
            idx = combo.findText(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            elif editable:
                combo.setCurrentText(value)

        set_combo(self.pth_combo, data.get("pth"), True)
        set_combo(self.index_combo, data.get("index"), True)
        set_combo(self.host_combo, data.get("host"), False)
        self._fill_devices()
        set_combo(self.in_combo, data.get("input"), True)
        set_combo(self.out_combo, data.get("output"), True)
        self.rb_sr_model.setChecked(data.get("sr_type") == "sr_model")
        self.rb_sr_dev.setChecked(data.get("sr_type") != "sr_model")
        f0 = data.get("f0method", "rmvpe")
        self.rb_pm.setChecked(f0 == "pm")
        self.rb_rmvpe.setChecked(f0 == "rmvpe")
        self.rb_fcpe.setChecked(f0 == "fcpe")
        self.chk_scope.setChecked(bool(data.get("show_scope", False)))
        self.chk_in_nr.setChecked(bool(data.get("input_nr", False)))
        self.chk_out_nr.setChecked(bool(data.get("output_nr", False)))
        self.chk_wasapi.setChecked(bool(data.get("wasapi_exclusive", False)))
        for key, value in (data.get("sliders") or {}).items():
            if key in self.sliders:
                try:
                    self.sliders[key].setValue(int(value))
                except Exception:
                    pass

    def _save_settings(self):
        data = {
            "pth": self.pth_combo.currentText(),
            "index": self.index_combo.currentText(),
            "host": self.host_combo.currentText(),
            "input": self.in_combo.currentText(),
            "output": self.out_combo.currentText(),
            "sr_type": "sr_model" if self.rb_sr_model.isChecked() else "sr_device",
            "f0method": "pm" if self.rb_pm.isChecked() else ("fcpe" if self.rb_fcpe.isChecked() else "rmvpe"),
            "show_scope": self.chk_scope.isChecked(),
            "input_nr": self.chk_in_nr.isChecked(),
            "output_nr": self.chk_out_nr.isChecked(),
            "wasapi_exclusive": self.chk_wasapi.isChecked(),
            "sliders": {k: s.value() for k, s in self.sliders.items()},
            "model_presets": self.model_presets,
            "pinned_models": self.pinned_models,
            "model_aliases": self.model_aliases,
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

    def _collect_values(self):
        eng = self._ensure_engine()
        v = dict(vars(eng.cfg))
        v.update({
            "pth_path": self._abs_pth(),
            "index_path": self._abs_index(),
            "sg_hostapi": self.host_combo.currentText(),
            "sg_wasapi_exclusive": self.chk_wasapi.isChecked(),
            "sg_input_device": self.in_combo.currentText(),
            "sg_output_device": self.out_combo.currentText(),
            "sr_model": self.rb_sr_model.isChecked(),
            "sr_device": self.rb_sr_dev.isChecked(),
            "threhold": self.sliders["threhold"].value(),
            "pitch": self.sliders["pitch"].value(),
            "formant": self.sliders["formant"].value() / 100.0,
            "index_rate": self.sliders["index_rate"].value() / 100.0,
            "rms_mix_rate": self.sliders["rms_mix_rate"].value() / 100.0,
            "deess": self.sliders["deess"].value() / 100.0,
            "block_time": self.sliders["block_time"].value() / 100.0,
            "crossfade_length": self.sliders["crossfade_length"].value() / 100.0,
            "extra_time": self.sliders["extra_time"].value() / 100.0,
            "pm": self.rb_pm.isChecked(),
            "rmvpe": self.rb_rmvpe.isChecked(),
            "fcpe": self.rb_fcpe.isChecked(),
            "I_noise_reduce": self.chk_in_nr.isChecked(),
            "O_noise_reduce": self.chk_out_nr.isChecked(),
            "show_scope": self.chk_scope.isChecked(),
        })
        return v

    def start_engine(self):
        if self.running or self.worker is not None:
            return
        if self.engine is None:
            self.append_log("引擎还在加载，请稍候…")
            return
        eng = self._ensure_engine()
        values = self._collect_values()
        eng.deesser_amount = values["deess"]
        eng.set_scope(True)
        eng.set_function("im" if self.rb_monitor.isChecked() else "vc")
        eng.set_eq_high(self.sliders["eq_high"].value())
        eng.set_voice_sim(self.sliders["voice_sim"].value() / 100.0)
        eng.set_gain(self.sliders["input_gain"].value() / 100.0,
                     self.sliders["output_gain"].value() / 100.0)
        self.lbl_restart.setVisible(False)
        self._save_settings()
        self.append_log("加载模型 %s …" % os.path.basename(values["pth_path"]))
        self.btn_start.setEnabled(False)
        self.btn_start.setText("正在启动…")
        self.worker = EngineWorker(eng, values)
        self.worker.log.connect(self.append_log)
        self.worker.ready.connect(self._on_ready)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _on_worker_finished(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.wait(3000)

    def _on_ready(self):
        self.running = True
        self._last_scope_seq = -1
        self._in_rms_q = []
        self._out_rms_q = []
        self._apply_run_ui(True, "● 运行中")
        self.status_timer.start(200)
        self.device_timer.start()
        self.wave_timer.start()
        self._poll_status()

    def _open_diagnostics(self):
        if self.engine is None:
            QMessageBox.information(self, "音质诊断", "音频引擎还在加载，请稍候。")
            return
        dlg = DiagnosticsDialog(self, self.engine)
        dlg.exec()

    def _on_failed(self, message):
        self.running = False
        self._apply_run_ui(False, "● 启动失败")
        self.append_log("启动失败：%s" % message)
        QMessageBox.warning(self, "启动失败", message)

    def stop_engine(self):
        if self.engine is not None:
            try:
                self.engine.stop_stream()
            except Exception as exc:  # noqa: BLE001
                self.append_log("停止异常：%s" % exc)
        self.status_timer.stop()
        self.device_timer.stop()
        self.wave_timer.stop()
        self.wave_out.clear()
        self.wave_in.clear()
        self.running = False
        self._last_delay_ms = 0
        self.stat_sr.setText("— Hz")
        self.stat_delay.setText("0 ms")
        self.stat_infer.setText("0 ms")
        self.stat_cb_avg.setText("—")
        self.stat_cb_p95.setText("—")
        self.stat_cb_p99.setText("—")
        self.stat_overrun.setText("0 / 0")
        self.lbl_side_stat.setText("待机 · 延迟 0 ms · 溢出 0")
        self._apply_run_ui(False, "● 待机")

    def _check_devices(self):
        if not self.running or self.engine is None:
            return
        try:
            import sounddevice as sd
            apis = sd.query_hostapis()
            hi = self.host_combo.currentIndex()
            if hi < 0 or hi >= len(apis):
                return
            devs = sd.query_devices()
            input_names = set()
            output_names = set()
            for di in apis[hi].get("devices", []):
                if di < 0 or di >= len(devs):
                    continue
                device = devs[di]
                if int(device.get("max_input_channels", 0) or 0) > 0:
                    input_names.add(device["name"])
                if int(device.get("max_output_channels", 0) or 0) > 0:
                    output_names.add(device["name"])
            missing = []
            if self.in_combo.currentText() not in input_names:
                missing.append("输入：" + self.in_combo.currentText())
            if self.out_combo.currentText() not in output_names:
                missing.append("输出：" + self.out_combo.currentText())
            if missing:
                msg = "音频设备已断开（%s）" % "，".join(missing)
                self.append_log(msg)
                try:
                    LOGGER.warning(msg)
                except Exception:
                    pass
                self.lbl_restart.setText("音频设备已断开，请重新选择设备后启动")
                self.lbl_restart.setVisible(True)
                self.stop_engine()
                self.refresh_devices()
        except Exception as exc:  # noqa: BLE001
            try:
                LOGGER.warning("device check failed: %s", exc)
            except Exception:
                pass

    def _poll_status(self):
        if self.engine is None:
            return
        try:
            st = self.engine.status()
        except Exception:
            return
        if st["running"]:
            self._last_delay_ms = int(st["delay_ms"])
            self.stat_sr.setText("%d Hz" % st["sr"])
            self.stat_delay.setText("%d ms" % st["delay_ms"])
            self.stat_infer.setText("%d ms" % st["infer_ms"])
            self.stat_cb_avg.setText("%.1f ms" % st.get("cb_avg_ms", 0.0))
            self.stat_cb_p95.setText("%.1f ms" % st.get("cb_p95_ms", 0.0))
            self.stat_cb_p99.setText("%.1f ms" % st.get("cb_p99_ms", 0.0))
            ov = int(st.get("overflows", 0))
            uf = int(st.get("underflows", 0))
            self.stat_overrun.setText("%d / %d" % (ov, uf))
            self.lbl_side_stat.setText("运行 · %d ms · 溢出 %d" % (st["delay_ms"], ov + uf))
            self._sync_mini_meta()

    def closeEvent(self, event):
        self._save_settings()
        if hasattr(self, "mini_bar") and self.mini_bar is not None:
            try:
                self.mini_bar.close()
            except Exception:
                pass
        if self.running:
            self.stop_engine()
        if self.worker is not None:
            try:
                self.worker.wait(5000)
            except Exception:
                pass
        super().closeEvent(event)


ERROR_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "rvc_studio_qt_error.log")


def _install_crash_log():
    import faulthandler
    import traceback

    try:
        fh = open(ERROR_LOG, "a", encoding="utf-8")
        faulthandler.enable(fh)
    except Exception:
        pass

    def hook(exc_type, exc, tb):
        try:
            with open(ERROR_LOG, "a", encoding="utf-8") as f:
                f.write("\n=== %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
                traceback.print_exception(exc_type, exc, tb, file=f)
        except Exception:
            pass
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = hook


_INSTANCE_LOCK = None


def main():
    _install_crash_log()
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Mavic.RVCStudio.v29")
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setWindowIcon(make_app_icon())

    from PySide6.QtCore import QLockFile
    lock = QLockFile(os.path.join(tempfile.gettempdir(), "rvc_studio_qt.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(150):
        QMessageBox.warning(None, "RVC Studio", "已经有一个 RVC Studio 在运行，请勿重复打开。")
        return
    global _INSTANCE_LOCK
    _INSTANCE_LOCK = lock
    tick = make_tick_icon(os.path.join(tempfile.gettempdir(), "rvc_qt_tick.png"))
    app.setStyleSheet(QSS.replace("__TICK__", tick.replace("\\", "/")))
    app.setFont(QFont("Microsoft YaHei UI", 10))
    win = Studio()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
