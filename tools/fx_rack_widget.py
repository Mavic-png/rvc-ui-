# -*- coding: utf-8 -*-
"""RVC Studio 工作室级模块化效果机架 UI（顶部可拖拽信号流导轨 + 中部精调面板 + 底部 12 款效果器自选库）。"""
import copy
import math
import time

from PySide6.QtCore import QMimeData, QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from tools.fx_rack import (
    DEFAULT_ORDER,
    FX_CATEGORIES,
    FX_CAT_COLORS,
    FX_CORE_ID,
    FX_PRESETS,
    FX_SPECS,
    default_rack_state,
    normalize_order,
    normalize_state,
)

_MIME_FX_ID = "application/x-rvc-studio-fx-id"


def _fmt_param_val(spec, val):
    dec = int(spec.get("decimals", 0))
    unit = spec.get("unit", "")
    if dec <= 0:
        return "%d%s" % (int(round(val)), unit)
    return ("%." + str(dec) + "f%s") % (float(val), unit)


def _cat_color(mid):
    if mid == FX_CORE_ID:
        return "#18181B"
    cat = FX_SPECS.get(mid, {}).get("category", "dynamics")
    return FX_CAT_COLORS.get(cat, "#10B981")


def _make_cat_dot_icon(color_hex):
    """分类筛选按钮上的 7px 彩色圆点图例（与效果器卡左侧色条一一对应）。"""
    pm = QPixmap(16, 16)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color_hex))
    p.drawEllipse(QRectF(1.0, 1.0, 6.0, 6.0))
    p.end()
    return QIcon(pm)


def _module_summary(mid, ms, gr_db=0.0):
    if not ms.get("enabled", False):
        return "已旁通"
    if mid == "gate":
        return "GR %.1fdB" % gr_db if gr_db < -0.5 else "阈值 %ddB" % int(round(ms.get("threshold_db", -42)))
    if mid == "compressor":
        return "GR %.1fdB" % gr_db if gr_db < -0.2 else "%.0fdB · %.1f:1" % (ms.get("threshold_db", -18), ms.get("ratio", 2.5))
    if mid == "deesser":
        return "强度 %d%%" % int(round(ms.get("amount", 30)))
    if mid == "limiter":
        return "GR %.1fdB" % gr_db if gr_db < -0.2 else "上限 %.1fdB" % ms.get("ceiling_db", -0.5)
    if mid == "eq":
        return "%dHz · %+.1fdB" % (int(round(ms.get("low_cut_hz", 80))), float(ms.get("high_shelf_db", 0.0)))
    if mid == "exciter":
        return "空气 %d%%" % int(round(ms.get("amount", 28)))
    if mid == "warmth":
        return "暖度 %d%%" % int(round(ms.get("drive", 30)))
    if mid in ("reverb", "hall_reverb"):
        return "%.1f%% · %.2fs" % (ms.get("wet_pct", 6.0), ms.get("decay_s", 0.22))
    if mid == "delay":
        return "%dms · %d%%" % (int(round(ms.get("time_ms", 240))), int(round(ms.get("wet_pct", 12))))
    if mid == "chorus":
        return "厚度 %d%%" % int(round(ms.get("mix_pct", 16)))
    if mid == "voice_sim":
        return "混合 %d%%" % int(round(ms.get("amount", 25)))
    return ""


class _GrMeterBar(QWidget):
    """实时衰减电平条（0 dB -> -18 dB）。"""

    def __init__(self, theme_getter, accent="#10B981", parent=None):
        super().__init__(parent)
        self._t = theme_getter
        self._accent = accent
        self._gr_db = 0.0
        self.setFixedHeight(8)

    def set_gr_db(self, gr_db, accent=None):
        if accent:
            self._accent = accent
        v = max(-18.0, min(0.0, float(gr_db)))
        if abs(v - self._gr_db) >= 0.08:
            self._gr_db = v
            self.update()

    def paintEvent(self, _ev):
        t = self._t()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 1, self.width(), self.height() - 2)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["TRACK"]))
        p.drawRoundedRect(r, 3, 3)
        frac = min(1.0, abs(self._gr_db) / 18.0)
        if frac > 0.005:
            w = max(4.0, r.width() * frac)
            p.setBrush(QColor(t["AMBER"] if abs(self._gr_db) > 6.5 else self._accent))
            p.drawRoundedRect(QRectF(r.right() - w, r.top(), w, r.height()), 3, 3)
        p.end()


class _PedalCard(QWidget):
    """硬件单块风格效果器卡片（自定义抗锯齿绘制顶部色条 + LED 开关 + 移出按钮 + 拖拽排序）。"""

    clicked = Signal(str)
    toggled = Signal(str)
    removed = Signal(str)

    def __init__(self, mid, theme_getter, parent=None):
        super().__init__(parent)
        self.mid = mid
        self._t = theme_getter
        self._is_core = (mid == FX_CORE_ID)
        self._accent = _cat_color(mid)
        self._selected = False
        self._enabled = True
        self._is_pre = False
        self._master_on = True
        self._hover = False
        self._dragging = False
        self._gr_db = 0.0
        self._summary = "前级 ◀ │ ▶ 后级" if self._is_core else ""
        self._press_pos = None
        self._drag_started = False
        self._style_key = None
        self.setFixedSize(102 if self._is_core else 108, 82)
        self.setCursor(Qt.ArrowCursor if self._is_core else Qt.OpenHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 10, 8, 7)
        lay.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(3)
        if not self._is_core:
            self._btn_pwr = QPushButton("●")
            self._btn_pwr.setFixedSize(16, 16)
            self._btn_pwr.setCursor(Qt.PointingHandCursor)
            self._btn_pwr.setToolTip("开关此效果器")
            self._btn_pwr.clicked.connect(lambda: self.toggled.emit(self.mid))
            top.addWidget(self._btn_pwr)
        else:
            self._btn_pwr = None

        self._lbl_tag = QLabel("⚡ CORE" if self._is_core else "后级")
        top.addWidget(self._lbl_tag)
        top.addStretch(1)

        if not self._is_core:
            self._btn_rm = QPushButton("×")
            self._btn_rm.setFixedSize(16, 16)
            self._btn_rm.setCursor(Qt.PointingHandCursor)
            self._btn_rm.setToolTip("从机架移出")
            self._btn_rm.clicked.connect(lambda: self.removed.emit(self.mid))
            top.addWidget(self._btn_rm)
        else:
            self._btn_rm = None
        lay.addLayout(top)

        title = "RVC 核心" if self._is_core else FX_SPECS[mid]["short"]
        self._lbl_name = QLabel(title)
        lay.addWidget(self._lbl_name)

        self._lbl_sub = QLabel(self._summary)
        lay.addWidget(self._lbl_sub)
        self.refresh_style()

    def set_visual(self, selected, enabled, is_pre, master_on, summary, gr_db=0.0):
        new_sel = bool(selected)
        new_en = bool(enabled)
        new_pre = bool(is_pre)
        new_master = bool(master_on)
        new_sum = summary or ""
        new_gr = float(gr_db or 0.0)
        drawn_gr = float(getattr(self, "_drawn_gr_db", self._gr_db))
        gr_changed = abs(new_gr - drawn_gr) > 0.08
        tag_changed = (not self._is_core) and (new_pre != self._is_pre)
        sum_changed = (new_sum != self._summary)
        self._selected = new_sel
        self._enabled = new_en
        self._is_pre = new_pre
        self._master_on = new_master
        self._summary = new_sum
        self._gr_db = new_gr
        if gr_changed:
            self._drawn_gr_db = new_gr
        if tag_changed:
            self._lbl_tag.setText("前级" if self._is_pre else "后级")
        if sum_changed:
            self._lbl_sub.setText(self._summary)
        self.refresh_style(dirty=gr_changed)

    def refresh_style(self, force=False, dirty=False):
        t = self._t()
        if self._is_core:
            fg = t["SEL_FG"]
            key = ("core", fg)
            if not force and key == self._style_key:
                if dirty:
                    self.update()
                return
            self._style_key = key
            self._lbl_tag.setStyleSheet("font-size: 9px; font-weight: 700; color: %s; border: none; background: transparent;" % fg)
            self._lbl_name.setStyleSheet("font-size: 12px; font-weight: 700; color: %s; border: none; background: transparent;" % fg)
            self._lbl_sub.setStyleSheet("font-size: 9px; color: %s; border: none; background: transparent;" % fg)
            self.update()
            return

        active = self._enabled and self._master_on
        key = (active, self._enabled, self._is_pre, self._selected, t["INK"], t["CARD"])
        if not force and key == self._style_key:
            if dirty:
                self.update()
            return
        self._style_key = key
        tag_c = t["AMBER"] if (self._is_pre and active) else t["HELPER"]
        name_c = t["INK"] if active else t["HELPER"]
        sub_c = t["SECOND"] if active else t["HELPER"]
        self._lbl_tag.setStyleSheet("font-size: 10px; font-weight: 600; color: %s; border: none; background: transparent;" % tag_c)
        self._lbl_name.setStyleSheet("font-size: 12px; font-weight: 700; color: %s; border: none; background: transparent;" % name_c)
        self._lbl_sub.setStyleSheet("font-size: 10px; color: %s; border: none; background: transparent;" % sub_c)
        if self._btn_pwr is not None:
            pwr_c = self._accent if active else t["DIS_BG"]
            self._btn_pwr.setText("●" if self._enabled else "○")
            self._btn_pwr.setStyleSheet(
                "QPushButton { border: none; background: transparent; color: %s; font-size: 11px; padding: 0; }" % pwr_c
            )
        if self._btn_rm is not None:
            self._btn_rm.setStyleSheet(
                "QPushButton { border: none; background: transparent; color: %s; font-size: 12px; padding: 0; }"
                "QPushButton:hover { color: %s; }" % (t["HELPER"], t["CLS_FG"])
            )
        self.update()

    def enterEvent(self, ev):
        self._hover = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover = False
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, _ev):
        t = self._t()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = QPainterPath()
        path.addRoundedRect(r, 10.0, 10.0)

        if self._is_core:
            p.fillPath(path, QColor(t["SEL_BG"]))
            p.setPen(QPen(QColor(t["SEL_BD"]), 1.2))
            p.drawPath(path)
            p.end()
            return

        active = self._enabled and self._master_on
        bg = QColor(t["CARD"] if active else t["SUBTILE"])
        p.fillPath(path, bg)

        # 顶部 3.5 px 分类点缀色条（裁切进圆角，精致高级）
        p.save()
        p.setClipPath(path)
        bar_col = QColor(self._accent) if active else QColor(t["TRACK"])
        p.fillRect(QRectF(r.left(), r.top(), r.width(), 4.0), bar_col)
        # 压缩/限幅/门限底部实时微衰减条
        if active and abs(self._gr_db) > 0.15:
            frac = min(1.0, abs(self._gr_db) / 18.0)
            p.fillRect(QRectF(r.left(), r.bottom() - 2.5, r.width() * frac, 2.5), QColor(self._accent))
        p.restore()

        if self._dragging:
            p.setPen(QPen(QColor(self._accent if active else t["INK"]), 2.0))
        elif self._selected:
            bd_col = QColor(self._accent if active else t["INK"])
            p.setPen(QPen(bd_col, 1.8))
        elif self._hover:
            p.setPen(QPen(QColor(t["BORDER_HI"]), 1.2))
        else:
            p.setPen(QPen(QColor(t["LINE"] if active else t["SUB_BD"]), 1.0))
        p.drawPath(path)
        p.end()

    def set_dragging(self, flag):
        f = bool(flag)
        if f != self._dragging:
            self._dragging = f
            self.setCursor(Qt.ClosedHandCursor if f else (Qt.ArrowCursor if self._is_core else Qt.OpenHandCursor))
            self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._press_pos = ev.globalPosition().toPoint()
            self._drag_started = False
            if not self._is_core:
                self.clicked.emit(self.mid)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._is_core or self._press_pos is None:
            return super().mouseMoveEvent(ev)
        if not (ev.buttons() & Qt.LeftButton):
            if self._drag_started:
                self._press_pos = None
                self._drag_started = False
                self.set_dragging(False)
                board = self.parent()
                if hasattr(board, "end_inline_drag"):
                    board.end_inline_drag(self.mid)
            else:
                self._press_pos = None
            return super().mouseMoveEvent(ev)
        gpos = ev.globalPosition().toPoint()
        board = self.parent()
        if not self._drag_started:
            if (gpos - self._press_pos).manhattanLength() < QApplication.startDragDistance():
                return super().mouseMoveEvent(ev)
            self._drag_started = True
            self.set_dragging(True)
            if hasattr(board, "begin_inline_drag"):
                board.begin_inline_drag(self.mid, self._press_pos.x())
        if hasattr(board, "update_inline_drag"):
            board.update_inline_drag(self.mid, gpos.x())
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            was_drag = self._drag_started
            self._press_pos = None
            self._drag_started = False
            if was_drag:
                self.set_dragging(False)
                board = self.parent()
                if hasattr(board, "end_inline_drag"):
                    board.end_inline_drag(self.mid)
                ev.accept()
                return
        super().mouseReleaseEvent(ev)

    def hideEvent(self, ev):
        if self._drag_started:
            self._press_pos = None
            self._drag_started = False
            self.set_dragging(False)
            board = self.parent()
            if hasattr(board, "cancel_inline_drag"):
                board.cancel_inline_drag(self.mid)
        super().hideEvent(ev)


class _SignalRailBoard(QWidget):
    """凹槽式丝滑信号流导轨（3+1 方案：无闪烁内联真控件跟手拖拽 + 180 ms 柔和缓出实时让位）。"""

    reordered = Signal(list, str, str)  # (new_order, hint, select_id)
    node_selected = Signal(str)
    node_toggled = Signal(str)
    node_removed = Signal(str)

    _PAD_X = 14
    _GAP = 14
    _IN_W = 28
    _OUT_W = 34
    _CARD_H = 82
    _BASE_Y = 14
    _LIFT_Y = 8

    def __init__(self, theme_getter, parent=None):
        super().__init__(parent)
        self._t = theme_getter
        self._order = list(DEFAULT_ORDER)
        self._cards = {}
        self._pos_x = {}
        self._pos_y = {}
        self._tgt_x = {}
        self._tgt_y = {}
        self._drag_mid = None
        self._drag_origin_gx = 0
        self._drag_origin_x = 0.0
        self._drag_slot = None
        self._drag_warn = False
        self._ext_mid = None
        self._ext_slot = None
        self._ext_warn = False
        self._gap_rect = None
        self._last_tick = 0.0

        self.setObjectName("transparentBox")
        self.setAcceptDrops(True)
        self.setMinimumHeight(108)

        self._lbl_in = QLabel("IN", self)
        self._lbl_in.setAlignment(Qt.AlignCenter)
        self._lbl_in.setFixedSize(self._IN_W, 22)
        self._lbl_out = QLabel("OUT", self)
        self._lbl_out.setAlignment(Qt.AlignCenter)
        self._lbl_out.setFixedSize(self._OUT_W, 22)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._tick_anim)

        self._style_endpoints()
        self._sync_widgets(animate=False)

    @staticmethod
    def _item_w(mid):
        return 102 if mid == FX_CORE_ID else 108

    def _get_or_make_card(self, mid):
        c = self._cards.get(mid)
        if c is None:
            c = _PedalCard(mid, self._t, self)
            c.clicked.connect(self.node_selected.emit)
            c.toggled.connect(self.node_toggled.emit)
            c.removed.connect(self.node_removed.emit)
            self._cards[mid] = c
        return c

    def _style_endpoints(self):
        t = self._t()
        st = (
            "QLabel { background: %s; color: %s; border: 1px solid %s; "
            "border-radius: 6px; font-size: 9px; font-weight: 700; }"
            % (t["CARD"], t["HELPER"], t["LINE"])
        )
        self._lbl_in.setStyleSheet(st)
        self._lbl_out.setStyleSheet(st)

    def _set_widget_target(self, w, tx, ty, animate):
        self._tgt_x[w] = float(tx)
        self._tgt_y[w] = float(ty)
        if (not animate) or (w not in self._pos_x):
            self._pos_x[w] = float(tx)
            self._pos_y[w] = float(ty)
            w.move(int(round(tx)), int(round(ty)))

    def _sync_widgets(self, animate=True):
        active_set = set(self._order)
        for mid, card in self._cards.items():
            if mid not in active_set:
                card.hide()
                self._pos_x.pop(card, None)
                self._pos_y.pop(card, None)
                self._tgt_x.pop(card, None)
                self._tgt_y.pop(card, None)
        for mid in self._order:
            self._get_or_make_card(mid).show()
        self._lbl_in.show()
        self._lbl_out.show()
        self._recompute_targets(animate=animate)

    def _recompute_targets(self, animate=True):
        in_y = self._BASE_Y + (self._CARD_H - 22) * 0.5
        self._set_widget_target(self._lbl_in, self._PAD_X, in_y, animate)
        x = float(self._PAD_X + self._IN_W + self._GAP)

        preview_mid = self._drag_mid or self._ext_mid
        preview_slot = self._drag_slot if self._drag_mid else self._ext_slot
        rest = [m for m in self._order if m != preview_mid] if preview_mid else list(self._order)

        self._gap_rect = None
        for idx in range(len(rest) + 1):
            if preview_mid is not None and idx == preview_slot:
                gw = float(self._item_w(preview_mid))
                self._gap_rect = QRectF(x, self._BASE_Y, gw, self._CARD_H)
                x += gw + self._GAP
            if idx < len(rest):
                mid = rest[idx]
                c = self._get_or_make_card(mid)
                self._set_widget_target(c, x, self._BASE_Y, animate)
                x += self._item_w(mid) + self._GAP

        if self._drag_mid is not None and self._drag_mid in self._cards:
            dc = self._cards[self._drag_mid]
            self._tgt_y[dc] = float(self._LIFT_Y)

        self._set_widget_target(self._lbl_out, x, in_y, animate)
        if self._drag_mid is None:
            total_w = int(math.ceil(x + self._OUT_W + self._PAD_X))
            want_w = max(total_w, 420)
            if self.minimumWidth() != want_w:
                self.setMinimumWidth(want_w)
        if animate:
            self._start_anim()
        self.update()

    def _start_anim(self):
        self._last_tick = time.perf_counter()
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def _tick_anim(self):
        now = time.perf_counter()
        dt = min(0.05, max(0.004, now - self._last_tick))
        self._last_tick = now
        # 柔和缓出（tau=34ms，约 130ms 顺滑跟手落位，无过冲、零布局抖动）
        alpha = 1.0 - math.exp(-dt / 0.034)
        moving = False
        drag_w = self._cards.get(self._drag_mid) if self._drag_mid else None
        for w, tx in list(self._tgt_x.items()):
            ty = self._tgt_y.get(w, float(self._BASE_Y))
            cx = self._pos_x.get(w, tx)
            cy = self._pos_y.get(w, ty)
            if w is not drag_w:
                dx = tx - cx
                if abs(dx) > 0.35:
                    cx += dx * alpha
                    moving = True
                else:
                    cx = tx
            dy = ty - cy
            if abs(dy) > 0.35:
                cy += dy * alpha
                moving = True
            else:
                cy = ty
            self._pos_x[w] = cx
            self._pos_y[w] = cy
            w.move(int(round(cx)), int(round(cy)))
        self.update()
        if not moving and self._drag_mid is None:
            self._anim_timer.stop()

    def sync_order_and_cards(self, state, selected_id, meters=None):
        meters = meters or {}
        order = normalize_order(state.get("order"))
        if self._drag_mid and self._drag_mid not in order:
            self.cancel_inline_drag(self._drag_mid)
        if order != self._order:
            self._order = list(order)
            self._sync_widgets(animate=True)
        core_idx = self._order.index(FX_CORE_ID)
        master_on = bool(state.get("master_enabled", True))
        mods = state.get("modules", {})
        for idx, mid in enumerate(self._order):
            card = self._get_or_make_card(mid)
            if mid == FX_CORE_ID:
                card.set_visual(False, True, False, master_on, "前 %d · 后 %d" % (core_idx, len(self._order) - core_idx - 1))
                continue
            ms = mods.get(mid, {})
            gr = float(meters.get(mid + "_gr_db", 0.0))
            card.set_visual(
                selected=(mid == selected_id),
                enabled=bool(ms.get("enabled", False)),
                is_pre=(idx < core_idx),
                master_on=master_on,
                summary=_module_summary(mid, ms, gr_db=gr),
                gr_db=gr,
            )

    def refresh_theme(self):
        self._style_endpoints()
        for mid in self._order:
            if mid in self._cards:
                self._cards[mid].refresh_style(force=True)
        self.update()

    def _compute_drop_slot(self, mid, center_x):
        """基于静止槽位中心计算落点（零抖动、左右对称），并自动约束仅限后级模块。"""
        rest = [m for m in self._order if m != mid]
        w_mid = float(self._item_w(mid))
        x = float(self._PAD_X + self._IN_W + self._GAP)
        best_slot = 0
        best_dist = 1e9
        for s in range(len(rest) + 1):
            c_s = x + w_mid * 0.5
            d = abs(float(center_x) - c_s)
            if d < best_dist:
                best_dist = d
                best_slot = s
            if s < len(rest):
                x += float(self._item_w(rest[s]) + self._GAP)
        core_idx = rest.index(FX_CORE_ID)
        warned = False
        if not FX_SPECS[mid]["allow_pre"] and best_slot <= core_idx:
            best_slot = core_idx + 1
            warned = True
        return rest, best_slot, warned

    def begin_inline_drag(self, mid, global_x):
        if mid not in self._order or mid == FX_CORE_ID:
            return
        card = self._get_or_make_card(mid)
        card.raise_()
        self._drag_mid = mid
        self._drag_origin_gx = int(global_x)
        self._drag_origin_x = float(self._pos_x.get(card, card.x()))
        self._drag_slot = self._order.index(mid)
        self._drag_warn = False
        self._recompute_targets(animate=True)

    def update_inline_drag(self, mid, global_x):
        if self._drag_mid != mid or mid not in self._cards:
            return
        card = self._cards[mid]
        min_x = float(self._PAD_X + self._IN_W + self._GAP)
        out_x = float(self._tgt_x.get(self._lbl_out, self.width() - self._OUT_W - self._PAD_X))
        max_x = max(min_x, out_x - float(self._GAP) - float(card.width()))
        cur_x = max(min_x, min(max_x, self._drag_origin_x + float(int(global_x) - self._drag_origin_gx)))
        self._pos_x[card] = cur_x
        self._tgt_x[card] = cur_x
        card.move(int(round(cur_x)), int(round(self._pos_y.get(card, self._LIFT_Y))))
        _, slot, warned = self._compute_drop_slot(mid, cur_x + card.width() * 0.5)
        if slot != self._drag_slot or warned != self._drag_warn:
            self._drag_slot = slot
            self._drag_warn = warned
            self._recompute_targets(animate=True)
        else:
            self.update()

    def end_inline_drag(self, mid):
        if self._drag_mid != mid:
            return
        slot = self._drag_slot
        warned = self._drag_warn
        rest = [m for m in self._order if m != mid]
        new_order = list(rest)
        new_order.insert(max(0, min(len(rest), int(slot or 0))), mid)
        new_order = normalize_order(new_order)
        self._drag_mid = None
        self._drag_slot = None
        self._drag_warn = False
        changed = (new_order != self._order)
        self._order = new_order
        # 松手后保留当前浮动坐标，让动画平滑滑进目标空槽并柔和落地
        self._recompute_targets(animate=True)
        hint = (
            "「%s」仅支持 RVC 后级（带空间/特效进 RVC 会影响音高识别），已自动贴靠后级首位" % FX_SPECS[mid]["name"]
            if warned else ""
        )
        if changed or hint:
            self.reordered.emit(new_order, hint, mid)

    def cancel_inline_drag(self, mid=None, animate=True):
        if self._drag_mid is None:
            return
        if mid is not None and self._drag_mid != mid:
            return
        cur = self._drag_mid
        if cur in self._cards:
            self._cards[cur].set_dragging(False)
        self._drag_mid = None
        self._drag_slot = None
        self._drag_warn = False
        self._recompute_targets(animate=animate)
        if not animate:
            self._anim_timer.stop()

    def hideEvent(self, ev):
        if self._drag_mid is not None:
            self.cancel_inline_drag(animate=False)
        if self._ext_mid is not None:
            self._restore_ext_hidden_card()
            self._ext_mid = None
            self._ext_slot = None
            self._ext_warn = False
            self._recompute_targets(animate=False)
        self._anim_timer.stop()
        super().hideEvent(ev)

    def _restore_ext_hidden_card(self):
        if self._ext_mid and self._ext_mid in self._order and self._ext_mid in self._cards:
            self._cards[self._ext_mid].show()

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasFormat(_MIME_FX_ID):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dragMoveEvent(self, ev):
        if not ev.mimeData().hasFormat(_MIME_FX_ID):
            ev.ignore()
            return
        mid = bytes(ev.mimeData().data(_MIME_FX_ID)).decode("utf-8", errors="ignore")
        if mid not in FX_SPECS:
            ev.ignore()
            return
        _, slot, warned = self._compute_drop_slot(mid, ev.position().x())
        if mid != self._ext_mid or slot != self._ext_slot or warned != self._ext_warn:
            if mid != self._ext_mid:
                self._restore_ext_hidden_card()
                if mid in self._order and mid in self._cards:
                    self._cards[mid].hide()
            self._ext_mid = mid
            self._ext_slot = slot
            self._ext_warn = warned
            self._recompute_targets(animate=True)
        ev.acceptProposedAction()

    def dragLeaveEvent(self, _ev):
        if self._ext_mid is not None:
            self._restore_ext_hidden_card()
            self._ext_mid = None
            self._ext_slot = None
            self._ext_warn = False
            self._recompute_targets(animate=True)

    def dropEvent(self, ev):
        if not ev.mimeData().hasFormat(_MIME_FX_ID):
            ev.ignore()
            return
        mid = bytes(ev.mimeData().data(_MIME_FX_ID)).decode("utf-8", errors="ignore")
        if mid not in FX_SPECS:
            ev.ignore()
            return
        was_mounted = mid in self._order
        rest, slot, warned = self._compute_drop_slot(mid, ev.position().x())
        gap_rect = QRectF(self._gap_rect) if self._gap_rect is not None else None
        self._restore_ext_hidden_card()
        self._ext_mid = None
        self._ext_slot = None
        self._ext_warn = False
        new_order = list(rest)
        new_order.insert(slot, mid)
        new_order = normalize_order(new_order)
        self._order = new_order
        # 若新模块刚从库中拖入，或已挂载模块从库拖放重排，直接从刚才裂开的空槽位置柔和落位
        if gap_rect is not None:
            c = self._get_or_make_card(mid)
            self._pos_x[c] = gap_rect.left()
            self._pos_y[c] = float(self._LIFT_Y)
            c.move(int(round(gap_rect.left())), int(self._LIFT_Y))
            c.show()
        self._sync_widgets(animate=True)
        if warned:
            hint = "「%s」仅支持 RVC 后级（带空间/特效进 RVC 会影响音高识别），已自动贴靠后级首位" % FX_SPECS[mid]["name"]
        elif not was_mounted:
            hint = "已将「%s」加入信号链并实时生效" % FX_SPECS[mid]["name"]
        else:
            hint = ""
        ev.acceptProposedAction()
        self.reordered.emit(new_order, hint, mid)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        t = self._t()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cy = self._BASE_Y + self._CARD_H * 0.5
        x_start = self._lbl_in.geometry().right()
        x_end = self._lbl_out.geometry().left()
        if x_end > x_start:
            wire_col = QColor(t["BORDER_HI"])
            p.setPen(QPen(wire_col, 1.6))
            p.drawLine(QPointF(x_start, cy), QPointF(x_end, cy))
            # 沿实际可见位置排序并绘制方向箭头（拖动时实时重连）
            items = [self._lbl_in.geometry()]
            for m in self._order:
                if m == self._drag_mid or m == self._ext_mid or m not in self._cards:
                    continue
                items.append(self._cards[m].geometry())
            if self._gap_rect is not None:
                items.append(self._gap_rect.toRect())
            items.append(self._lbl_out.geometry())
            items.sort(key=lambda r: r.left())
            p.setPen(Qt.NoPen)
            p.setBrush(wire_col)
            for a, b in zip(items, items[1:]):
                if b.left() - a.right() >= 6:
                    mx = (a.right() + b.left()) * 0.5
                    tri = QPolygonF([QPointF(mx + 3.2, cy), QPointF(mx - 2.6, cy - 3.2), QPointF(mx - 2.6, cy + 3.2)])
                    p.drawPolygon(tri)

        # 空槽虚线磁吸占位框（拖放目标可视化）
        if self._gap_rect is not None:
            warn = self._drag_warn if self._drag_mid else self._ext_warn
            pcol = QColor(t["AMBER"] if warn else t["GREEN"])
            fill_c = QColor(pcol)
            fill_c.setAlpha(20)
            p.setBrush(fill_c)
            pen = QPen(pcol, 1.5, Qt.DashLine)
            pen.setDashPattern([4, 3])
            p.setPen(pen)
            p.drawRoundedRect(self._gap_rect.adjusted(1.5, 1.5, -1.5, -1.5), 10.0, 10.0)

        # 为正在浮起跟手拖动的真控件绘制柔和悬浮阴影
        if self._drag_mid and self._drag_mid in self._cards:
            dr = QRectF(self._cards[self._drag_mid].geometry())
            p.setPen(Qt.NoPen)
            sh = QColor(0, 0, 0, 38)
            p.setBrush(sh)
            p.drawRoundedRect(dr.adjusted(3, 7, 3, 7), 10.0, 10.0)
        p.end()


class _LibModuleCard(QWidget):
    """底部效果器库单卡：支持点击 `+` 加入机架，也支持按住直接拖放到上方信号流轨道任意位置。"""

    add_clicked = Signal(str)
    focus_clicked = Signal(str)

    def __init__(self, mid, theme_getter, parent=None):
        super().__init__(parent)
        self.mid = mid
        self._t = theme_getter
        self._spec = FX_SPECS[mid]
        self._accent = _cat_color(mid)
        self._mounted = False
        self._hover = False
        self._press_pos = None
        self.setFixedHeight(72)
        self.setCursor(Qt.OpenHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(13, 8, 10, 8)
        lay.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        self._lbl_name = QLabel(self._spec["name"])
        top.addWidget(self._lbl_name)
        top.addStretch(1)
        self._btn_act = QPushButton("+ 添加")
        self._btn_act.setFixedHeight(20)
        self._btn_act.setCursor(Qt.PointingHandCursor)
        self._btn_act.clicked.connect(self._on_act)
        top.addWidget(self._btn_act)
        lay.addLayout(top)

        self._lbl_desc = QLabel(self._spec.get("desc", ""))
        lay.addWidget(self._lbl_desc)

        bot = QHBoxLayout()
        bot.setContentsMargins(0, 0, 0, 0)
        self._lbl_scope = QLabel("可跨前后级" if self._spec["allow_pre"] else "仅限 RVC 后级")
        bot.addWidget(self._lbl_scope)
        bot.addStretch(1)
        lay.addLayout(bot)
        self.refresh_style()

    def _on_act(self):
        if self._mounted:
            self.focus_clicked.emit(self.mid)
        else:
            self.add_clicked.emit(self.mid)

    def set_mounted(self, mounted):
        m = bool(mounted)
        if m != self._mounted:
            self._mounted = m
            self.refresh_style()

    def refresh_style(self):
        t = self._t()
        self._lbl_name.setStyleSheet("font-size: 12px; font-weight: 700; color: %s; border: none; background: transparent;" % t["INK"])
        self._lbl_desc.setStyleSheet("font-size: 10px; color: %s; border: none; background: transparent;" % t["SECOND"])
        scope_c = t["AMBER"] if self._spec["allow_pre"] else t["HELPER"]
        self._lbl_scope.setStyleSheet("font-size: 9px; font-weight: 600; color: %s; border: none; background: transparent;" % scope_c)
        if self._mounted:
            self._btn_act.setText("✓ 已挂载")
            self._btn_act.setStyleSheet(
                "QPushButton { background: %s; color: %s; border: 1px solid %s; "
                "border-radius: 6px; padding: 0 7px; font-size: 10px; font-weight: 600; }"
                % (t["GREEN_BG"], t["GREEN"], t["GREEN_BD"])
            )
        else:
            self._btn_act.setText("+ 添加")
            self._btn_act.setStyleSheet(
                "QPushButton { background: %s; color: %s; border: 1px solid %s; "
                "border-radius: 6px; padding: 0 8px; font-size: 10px; font-weight: 600; }"
                "QPushButton:hover { border-color: %s; }"
                % (t["SUBTILE"], t["INK"], t["LINE"], self._accent)
            )
        self.update()

    def enterEvent(self, ev):
        self._hover = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover = False
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, _ev):
        t = self._t()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = QPainterPath()
        path.addRoundedRect(r, 9.0, 9.0)
        p.fillPath(path, QColor(t["CARD"]))
        p.save()
        p.setClipPath(path)
        p.fillRect(QRectF(r.left(), r.top(), 3.5, r.height()), QColor(self._accent))
        p.restore()
        bd = QColor(self._accent if self._hover else (t["BORDER_HI"] if self._mounted else t["LINE"]))
        p.setPen(QPen(bd, 1.2 if self._hover else 1.0))
        p.drawPath(path)
        p.end()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._press_pos = ev.position().toPoint()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._press_pos is None or not (ev.buttons() & Qt.LeftButton):
            return super().mouseMoveEvent(ev)
        if (ev.position().toPoint() - self._press_pos).manhattanLength() < QApplication.startDragDistance():
            return super().mouseMoveEvent(ev)
        self._press_pos = None
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(_MIME_FX_ID, self.mid.encode("utf-8"))
        drag.setMimeData(mime)
        pm = self.grab()
        ghost = QPixmap(pm.size())
        ghost.fill(Qt.transparent)
        gp = QPainter(ghost)
        gp.setOpacity(0.84)
        gp.drawPixmap(0, 0, pm)
        gp.end()
        drag.setPixmap(ghost)
        drag.setHotSpot(QPoint(pm.width() // 2, pm.height() // 2))
        drag.exec(Qt.MoveAction)


class FxRackPage(QScrollArea):
    """工作室级模块化「效果机架」页：顶部精简总控 + 凹槽导线拖放轨 + 选中精调面板 + 底部 12 款效果器自选库。"""

    state_changed = Signal(dict)

    def __init__(self, theme_getter, card_factory, slider_factory=None, modern=False, parent=None):
        super().__init__(parent)
        self._t = theme_getter
        self._card_factory = card_factory
        self._slider_factory = slider_factory
        self._modern = bool(modern)
        self._state = default_rack_state()
        self._selected_id = "deesser"
        self._active_cat = "all"
        self._guard = False
        self._meters = {"gate_gr_db": 0.0, "compressor_gr_db": 0.0, "limiter_gr_db": 0.0}
        self._param_controls = {}
        self._cat_btns = {}
        self._lib_cards = {}

        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(16, 12, 16, 18)
        lay.setSpacing(12)

        # 1. 顶部精简总控条 + 凹槽信号流导轨（合体成一张高级工作室主卡）
        rail_tip = (
            "拖拽效果块排序，拖过 ⚡ RVC 核心可切前/后级 · 0 ms 额外延迟"
            if self._modern else
            "按住效果块左右拖过 ⚡ RVC 核心自由排前后级 · 0 ms 额外延迟"
        )
        self._rail_card, l_rail = card_factory("效果机架 · 信号流轨道", rail_tip)
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.btn_master = QPushButton("● 机架开启")
        self.btn_master.setObjectName("ghost")
        self.btn_master.setCursor(Qt.PointingHandCursor)
        self.btn_master.setToolTip("一键总旁通，秒听裸 RVC 与机架润色对比")
        self.btn_master.clicked.connect(self._toggle_master)
        ctrl.addWidget(self.btn_master)

        self.lbl_count = QLabel("已挂载 2 个")
        self.lbl_count.setObjectName("sectionHint")
        ctrl.addWidget(self.lbl_count)
        ctrl.addStretch(1)

        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(180)
        self.preset_combo.setMaximumWidth(230)
        for pk, pv in FX_PRESETS.items():
            self.preset_combo.addItem(pv["label"], pk)
        ctrl.addWidget(self.preset_combo)

        btn_apply_p = QPushButton("应用预设")
        btn_apply_p.setObjectName("ghost")
        btn_apply_p.setCursor(Qt.PointingHandCursor)
        btn_apply_p.clicked.connect(self._apply_selected_preset)
        ctrl.addWidget(btn_apply_p)

        btn_clear = QPushButton("清空")
        btn_clear.setObjectName("ghost")
        btn_clear.setCursor(Qt.PointingHandCursor)
        btn_clear.setToolTip("卸下全部效果器（仅保留 RVC 核心直出）")
        btn_clear.clicked.connect(self._clear_rack)
        ctrl.addWidget(btn_clear)
        l_rail.addLayout(ctrl)

        # 凹槽式信号流轨道容器
        self._rail_well = QFrame()
        self._rail_well.setObjectName("fxRailWell")
        well_lay = QVBoxLayout(self._rail_well)
        well_lay.setContentsMargins(2, 2, 2, 2)
        well_lay.setSpacing(0)

        self._chain_scroll = QScrollArea()
        self._chain_scroll.setObjectName("transparentBox")
        self._chain_scroll.viewport().setObjectName("transparentBox")
        self._chain_scroll.setWidgetResizable(True)
        self._chain_scroll.setFrameShape(QFrame.NoFrame)
        self._chain_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._chain_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._chain_scroll.setFixedHeight(112)
        self.chain_board = _SignalRailBoard(theme_getter, self)
        self.chain_board.reordered.connect(self._on_board_reordered)
        self.chain_board.node_selected.connect(self._select_module)
        self.chain_board.node_toggled.connect(self._toggle_module)
        self.chain_board.node_removed.connect(self._remove_module)
        self._chain_scroll.setWidget(self.chain_board)
        well_lay.addWidget(self._chain_scroll)
        l_rail.addWidget(self._rail_well)

        self.lbl_chain_hint = QLabel(
            "" if self._modern else "提示：可直接从下方「效果器库」点 + 添加，或按住直接拖放到上方轨道的任意位置。"
        )
        self.lbl_chain_hint.setObjectName("sectionHint")
        self.lbl_chain_hint.setWordWrap(True)
        if self._modern:
            self.lbl_chain_hint.setVisible(False)
        l_rail.addWidget(self.lbl_chain_hint)
        lay.addWidget(self._rail_card)

        # 2. 中部选中模块精调面板
        self._insp_card, l_insp = card_factory("参数精调", "点选上方已挂载的任意效果块进行微调")
        self._build_inspector(l_insp)
        lay.addWidget(self._insp_card)

        # 3. 底部自选效果器库（12 款，4 分类筛选）
        lib_tip = (
            "点「+ 添加」或直接拖入上方轨道"
            if self._modern else
            "点「+ 添加」加入机架，或按住直接拖到上方导轨（可拖至 ⚡ RVC 左侧作前级）"
        )
        self._lib_card, l_lib = card_factory("效果器库（12 款广播级模块）", lib_tip)
        self._build_library(l_lib)
        lay.addWidget(self._lib_card)

        lay.addStretch(1)
        self.setWidget(inner)
        self._style_well()
        self._refresh_all_views()

    def _style_well(self):
        t = self._t()
        self._rail_well.setStyleSheet(
            "QFrame#fxRailWell { background: %s; border: 1px solid %s; border-radius: 12px; }"
            % (t["SUBTILE"], t["SUB_BD"])
        )
        self._chain_scroll.horizontalScrollBar().setStyleSheet(
            "QScrollBar:horizontal { background: transparent; height: 6px; margin: 0 8px 2px 8px; }"
            "QScrollBar::handle:horizontal { background: %s; border-radius: 3px; min-width: 28px; }"
            "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; background: none; }"
            "QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }"
            % t["SCROLL"]
        )

    def _build_inspector(self, parent_lay):
        self._insp_empty = QLabel("当前机架未挂载效果器，请从下方「效果器库」点 + 添加或直接拖入上方轨道。")
        self._insp_empty.setObjectName("sectionHint")
        parent_lay.addWidget(self._insp_empty)

        self._insp_body = QWidget()
        self._insp_body.setObjectName("transparentBox")
        blay = QVBoxLayout(self._insp_body)
        blay.setContentsMargins(0, 0, 0, 0)
        blay.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self._lbl_insp_dot = QLabel("●")
        self._lbl_insp_dot.setStyleSheet("font-size: 13px; border: none; background: transparent;")
        hdr.addWidget(self._lbl_insp_dot)
        self.lbl_insp_name = QLabel("")
        self.lbl_insp_name.setStyleSheet("font-size: 14px; font-weight: 700; border: none; background: transparent;")
        hdr.addWidget(self.lbl_insp_name)
        self.lbl_insp_pos = QLabel("")
        self.lbl_insp_pos.setObjectName("sectionHint")
        hdr.addWidget(self.lbl_insp_pos)
        hdr.addStretch(1)

        self.btn_move_l = QPushButton("◀ 左移")
        self.btn_move_l.setObjectName("ghost")
        self.btn_move_l.setCursor(Qt.PointingHandCursor)
        self.btn_move_l.clicked.connect(lambda: self._shift_selected(-1))
        hdr.addWidget(self.btn_move_l)

        self.btn_move_r = QPushButton("右移 ▶")
        self.btn_move_r.setObjectName("ghost")
        self.btn_move_r.setCursor(Qt.PointingHandCursor)
        self.btn_move_r.clicked.connect(lambda: self._shift_selected(1))
        hdr.addWidget(self.btn_move_r)

        self.btn_mod_toggle = QPushButton("● 已启用")
        self.btn_mod_toggle.setObjectName("ghost")
        self.btn_mod_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_mod_toggle.clicked.connect(lambda: self._toggle_module(self._selected_id))
        hdr.addWidget(self.btn_mod_toggle)

        btn_mod_reset = QPushButton("重置")
        btn_mod_reset.setObjectName("ghost")
        btn_mod_reset.setCursor(Qt.PointingHandCursor)
        btn_mod_reset.clicked.connect(self._reset_selected_module)
        hdr.addWidget(btn_mod_reset)

        btn_mod_rm = QPushButton("移出")
        btn_mod_rm.setObjectName("ghost")
        btn_mod_rm.setCursor(Qt.PointingHandCursor)
        btn_mod_rm.clicked.connect(lambda: self._remove_module(self._selected_id))
        hdr.addWidget(btn_mod_rm)
        blay.addLayout(hdr)

        self.lbl_insp_tip = QLabel("")
        self.lbl_insp_tip.setObjectName("sectionHint")
        self.lbl_insp_tip.setWordWrap(True)
        blay.addWidget(self.lbl_insp_tip)

        self._gr_row = QWidget()
        self._gr_row.setObjectName("transparentBox")
        gr_lay = QHBoxLayout(self._gr_row)
        gr_lay.setContentsMargins(0, 2, 0, 2)
        gr_lay.setSpacing(10)
        lbl_gr = QLabel("实时衰减 (GR)")
        lbl_gr.setObjectName("sectionHint")
        gr_lay.addWidget(lbl_gr)
        self.gr_meter = _GrMeterBar(self._t, parent=self._gr_row)
        gr_lay.addWidget(self.gr_meter, 1)
        self.lbl_gr_val = QLabel("0.0 dB")
        self.lbl_gr_val.setFixedWidth(54)
        self.lbl_gr_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_gr_val.setObjectName("sectionHint")
        gr_lay.addWidget(self.lbl_gr_val)
        blay.addWidget(self._gr_row)

        self._params_host = QWidget()
        self._params_host.setObjectName("transparentBox")
        self._params_grid = QGridLayout(self._params_host)
        self._params_grid.setContentsMargins(0, 2, 0, 0)
        self._params_grid.setHorizontalSpacing(24)
        self._params_grid.setVerticalSpacing(12)
        blay.addWidget(self._params_host)
        parent_lay.addWidget(self._insp_body)

    def _build_library(self, parent_lay):
        cat_row = QHBoxLayout()
        cat_row.setSpacing(6)
        for ck, clabel in FX_CATEGORIES:
            b = QPushButton((" " + clabel) if (self._modern and ck in FX_CAT_COLORS) else clabel)
            if self._modern and ck in FX_CAT_COLORS:
                b.setIcon(_make_cat_dot_icon(FX_CAT_COLORS[ck]))
                b.setIconSize(QSize(8, 8))
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(26)
            b.clicked.connect(lambda _c=False, _k=ck: self._set_cat_filter(_k))
            cat_row.addWidget(b)
            self._cat_btns[ck] = b
        cat_row.addStretch(1)
        parent_lay.addLayout(cat_row)

        self._lib_host = QWidget()
        self._lib_host.setObjectName("transparentBox")
        self._lib_grid = QGridLayout(self._lib_host)
        self._lib_grid.setContentsMargins(0, 4, 0, 0)
        self._lib_grid.setHorizontalSpacing(10)
        self._lib_grid.setVerticalSpacing(10)
        for col in range(3):
            self._lib_grid.setColumnStretch(col, 1)
        for mid in FX_SPECS:
            lc = _LibModuleCard(mid, self._t, self._lib_host)
            lc.setMinimumWidth(0)
            lc.add_clicked.connect(self._mount_module)
            lc.focus_clicked.connect(self._select_module)
            self._lib_cards[mid] = lc
        parent_lay.addWidget(self._lib_host)
        self._rebuild_lib_grid()

    def _set_cat_filter(self, cat_key):
        self._active_cat = cat_key
        self._rebuild_lib_grid()
        self._style_cat_buttons()

    def _style_cat_buttons(self):
        t = self._t()
        for ck, b in self._cat_btns.items():
            sel = (ck == self._active_cat)
            if sel:
                b.setStyleSheet(
                    "QPushButton { background: %s; color: %s; border: 1px solid %s; "
                    "border-radius: 7px; padding: 0 11px; font-size: 11px; font-weight: 600; }"
                    % (t["SEL_BG"], t["SEL_FG"], t["SEL_BD"])
                )
            else:
                b.setStyleSheet(
                    "QPushButton { background: %s; color: %s; border: 1px solid %s; "
                    "border-radius: 7px; padding: 0 11px; font-size: 11px; }"
                    "QPushButton:hover { border-color: %s; }"
                    % (t["SUBTILE"], t["SECOND"], t["SUB_BD"], t["BORDER_HI"])
                )

    def _rebuild_lib_grid(self):
        while self._lib_grid.count():
            it = self._lib_grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
        visible = [
            mid for mid, sp in FX_SPECS.items()
            if self._active_cat == "all" or sp["category"] == self._active_cat
        ]
        for idx, mid in enumerate(visible):
            card = self._lib_cards[mid]
            card.show()
            self._lib_grid.addWidget(card, idx // 3, idx % 3)

    def _rebuild_inspector_sliders(self):
        while self._params_grid.count():
            it = self._params_grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._param_controls = {}
        mid = self._selected_id
        if not mid or mid not in FX_SPECS:
            return
        spec = FX_SPECS[mid]
        ms = self._state["modules"][mid]
        for idx, p in enumerate(spec["params"]):
            box = QWidget(self._params_host)
            box.setObjectName("transparentBox")
            vl = QVBoxLayout(box)
            vl.setContentsMargins(0, 0, 0, 0)
            vl.setSpacing(5)
            hl = QHBoxLayout()
            hl.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(p["label"])
            lbl.setStyleSheet("font-size: 12px; font-weight: 500; border: none; background: transparent;")
            val_lbl = QLabel(_fmt_param_val(p, ms.get(p["key"], p["default"])))
            val_lbl.setStyleSheet("font-size: 12px; font-weight: 600; border: none; background: transparent;")
            hl.addWidget(lbl)
            hl.addStretch(1)
            hl.addWidget(val_lbl)
            vl.addLayout(hl)

            step = float(p.get("step", 1.0))
            steps_n = max(1, int(round((float(p["max"]) - float(p["min"])) / step)))
            cur_v = float(ms.get(p["key"], p["default"]))
            init_raw = max(0, min(steps_n, int(round((cur_v - float(p["min"])) / step))))
            if self._slider_factory is not None:
                is_bi = (abs(float(p["min"]) + float(p["max"])) < 1e-6 and float(p["max"]) > 0.0)
                sl = self._slider_factory(0, steps_n, init_raw, bipolar=is_bi)
            else:
                sl = QSlider(Qt.Horizontal)
                sl.setRange(0, steps_n)
                sl.setValue(init_raw)
            sl.valueChanged.connect(
                lambda raw, _m=mid, _p=p, _vl=val_lbl: self._on_param_slider(_m, _p, raw, _vl)
            )
            vl.addWidget(sl)
            self._param_controls[p["key"]] = (sl, val_lbl, p)
            self._params_grid.addWidget(box, idx // 2, idx % 2)

    def _emit_state(self):
        if not self._guard:
            self.state_changed.emit(copy.deepcopy(self._state))

    def _mounted_fx_ids(self):
        return [m for m in self._state["order"] if m != FX_CORE_ID]

    def _refresh_all_views(self, rebuild_sliders=True):
        t = self._t()
        master_on = bool(self._state.get("master_enabled", True))
        self.btn_master.setText("● 机架开启" if master_on else "○ 机架旁通")
        self.btn_master.setStyleSheet(
            "QPushButton { color: %s; font-weight: 700; }" % (t["GREEN"] if master_on else t["HELPER"])
        )
        mounted = self._mounted_fx_ids()
        self.lbl_count.setText("已挂载 %d / %d 个" % (len(mounted), len(FX_SPECS)))
        if self._selected_id not in mounted:
            self._selected_id = mounted[0] if mounted else ""
            rebuild_sliders = True

        self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)
        mounted_set = set(mounted)
        for mid, lc in self._lib_cards.items():
            lc.set_mounted(mid in mounted_set)
        self._style_cat_buttons()

        has_sel = bool(self._selected_id and self._selected_id in FX_SPECS)
        self._insp_empty.setVisible(not has_sel)
        self._insp_body.setVisible(has_sel)
        if not has_sel:
            return

        mid = self._selected_id
        spec = FX_SPECS[mid]
        ms = self._state["modules"][mid]
        order = self._state["order"]
        idx = order.index(mid)
        core_idx = order.index(FX_CORE_ID)
        pos_txt = (
            "前级 · 第 %d 位（进 RVC 之前）" % (idx + 1)
            if idx < core_idx else
            "后级 · 第 %d 位（出 RVC 之后）" % (idx - core_idx)
        )
        accent = _cat_color(mid)
        self._lbl_insp_dot.setStyleSheet("font-size: 13px; color: %s; border: none; background: transparent;" % accent)
        self.lbl_insp_name.setText(spec["name"])
        self.lbl_insp_pos.setText(pos_txt)
        self.lbl_insp_tip.setText(spec["tip"])
        mod_on = bool(ms.get("enabled", False))
        self.btn_mod_toggle.setText("● 已启用" if mod_on else "○ 已旁通")
        self.btn_mod_toggle.setStyleSheet(
            "QPushButton { color: %s; font-weight: 600; }" % (accent if mod_on else t["HELPER"])
        )
        self.btn_move_l.setEnabled((idx > 0) and (spec["allow_pre"] or idx > core_idx + 1))
        self.btn_move_r.setEnabled(idx < len(order) - 1)
        self._gr_row.setVisible(mid in ("gate", "compressor", "limiter"))
        if rebuild_sliders:
            self._guard = True
            try:
                self._rebuild_inspector_sliders()
            finally:
                self._guard = False
        self._refresh_gr_display()

    def _refresh_gr_display(self):
        mid = self._selected_id
        gr = float(self._meters.get(mid + "_gr_db", 0.0)) if mid in ("gate", "compressor", "limiter") else 0.0
        self.gr_meter.set_gr_db(gr, accent=_cat_color(mid))
        self.lbl_gr_val.setText("%.1f dB" % gr)

    def _on_param_slider(self, mid, spec, raw, val_lbl):
        val = max(float(spec["min"]), min(float(spec["max"]), float(spec["min"]) + float(raw) * float(spec.get("step", 1.0))))
        val_lbl.setText(_fmt_param_val(spec, val))
        if self._guard:
            return
        self._state["modules"][mid][spec["key"]] = val
        self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)
        self._emit_state()

    def _set_chain_hint(self, text):
        self.lbl_chain_hint.setText(text)
        if self._modern:
            self.lbl_chain_hint.setVisible(bool(text))

    def focus_module(self, mid, fallback_cat=None):
        """外部跳转聚焦：已挂载则选中精调，未挂载则切到对应分类便于一键添加。"""
        if mid in self._state.get("order", []):
            self._select_module(mid)
            self.ensureWidgetVisible(self._insp_card, 0, 16)
            return
        if fallback_cat and fallback_cat in self._cat_btns:
            self._set_cat_filter(fallback_cat)
            if hasattr(self, "_lib_card"):
                self.ensureWidgetVisible(self._lib_card, 0, 16)

    def _mount_module(self, mid):
        if mid not in FX_SPECS:
            return
        order = list(self._state["order"])
        if mid not in order:
            # 默认挂在限幅器之前（若无限幅器则挂在链尾）
            ins = order.index("limiter") if ("limiter" in order and mid != "limiter") else len(order)
            order.insert(ins, mid)
            self._state["order"] = normalize_order(order)
            self._state["modules"][mid]["enabled"] = True
            self._set_chain_hint("已挂载「%s」，可拖动其位置自由调整前后级。" % FX_SPECS[mid]["name"])
        self._selected_id = mid
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _remove_module(self, mid):
        if mid not in FX_SPECS or mid not in self._state["order"]:
            return
        self._state["order"] = [m for m in self._state["order"] if m != mid]
        self._set_chain_hint("已从机架移出「%s」（参数保留，随时可在下方重新添加）。" % FX_SPECS[mid]["name"])
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _clear_rack(self):
        self._state["order"] = [FX_CORE_ID]
        self._selected_id = ""
        self._set_chain_hint("已清空机架（当前仅 RVC 核心直出，可在下方效果器库自由选配）。")
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _select_module(self, mid):
        if mid not in FX_SPECS or mid not in self._state["order"]:
            return
        if mid != self._selected_id:
            self._selected_id = mid
            self._refresh_all_views(rebuild_sliders=True)

    def _toggle_module(self, mid):
        if mid not in FX_SPECS:
            return
        self._state["modules"][mid]["enabled"] = not bool(self._state["modules"][mid].get("enabled", False))
        self._refresh_all_views(rebuild_sliders=False)
        self._emit_state()

    def _toggle_master(self):
        self._state["master_enabled"] = not bool(self._state.get("master_enabled", True))
        self._refresh_all_views(rebuild_sliders=False)
        self._emit_state()

    def _on_board_reordered(self, new_order, hint, select_id):
        was_mounted = set(self._state["order"])
        self._state["order"] = normalize_order(new_order)
        if select_id and select_id in FX_SPECS:
            if select_id not in was_mounted:
                self._state["modules"][select_id]["enabled"] = True
            self._selected_id = select_id
        self._set_chain_hint(hint or "已更新信号流顺序并实时热生效。")
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _shift_selected(self, delta):
        mid = self._selected_id
        if not mid or mid not in self._state["order"]:
            return
        order = list(self._state["order"])
        idx = order.index(mid)
        target = idx + int(delta)
        if target < 0 or target >= len(order):
            return
        order.pop(idx)
        order.insert(target, mid)
        fixed = normalize_order(order)
        if fixed == self._state["order"]:
            if not FX_SPECS[mid]["allow_pre"]:
                self._set_chain_hint("「%s」仅支持放在 RVC 后级。" % FX_SPECS[mid]["name"])
            return
        self._state["order"] = fixed
        self._refresh_all_views(rebuild_sliders=False)
        self._emit_state()

    def _apply_selected_preset(self):
        pk = self.preset_combo.currentData()
        preset = FX_PRESETS.get(pk)
        if not preset:
            return
        st = copy.deepcopy(self._state)
        st["master_enabled"] = True
        st["order"] = list(preset["order"])
        for mid, vals in preset["modules"].items():
            if mid in st["modules"]:
                st["modules"][mid].update(vals)
        self._state = normalize_state(st)
        mounted = self._mounted_fx_ids()
        self._selected_id = mounted[0] if mounted else ""
        self._set_chain_hint("已应用预设：%s" % preset["label"])
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _reset_selected_module(self):
        mid = self._selected_id
        if not mid or mid not in FX_SPECS:
            return
        spec = FX_SPECS[mid]
        m = {"enabled": True}
        for p in spec["params"]:
            m[p["key"]] = float(p["default"])
        self._state["modules"][mid] = m
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def get_state(self):
        return copy.deepcopy(self._state)

    def set_state(self, raw_state, silent=True):
        self._state = normalize_state(raw_state)
        self._dirty_view = False
        if not self.isVisible():
            self._dirty_view = True
        else:
            self._guard = True
            try:
                self._refresh_all_views(rebuild_sliders=True)
            finally:
                self._guard = False
        if not silent:
            self._emit_state()

    def get_module_param(self, mid, key, default=0.0):
        mods = self._state.get("modules") or {}
        return float(mods.get(mid, {}).get(key, default))

    def update_module_param(self, mid, key, val, enabled=None, ensure_mounted=False):
        """轻量原地更新单个模块参数（含合法范围夹紧与导轨规范化），避免反复重建控件树。"""
        mods = self._state.get("modules") or {}
        if mid not in mods or mid not in FX_SPECS:
            return self._state
        ms = mods[mid]
        v = float(val)
        for p in FX_SPECS[mid]["params"]:
            if p["key"] == key:
                v = max(float(p["min"]), min(float(p["max"]), v))
                break
        ms[key] = v
        if enabled is not None:
            ms["enabled"] = bool(enabled)
        order = self._state["order"]
        order_changed = False
        if ensure_mounted and mid not in order:
            ins = order.index("limiter") if "limiter" in order else len(order)
            order.insert(ins, mid)
            self._state["order"] = normalize_order(order)
            order_changed = True
        if not self.isVisible():
            self._dirty_view = True
            return self._state
        self._guard = True
        try:
            if order_changed:
                self._refresh_all_views(rebuild_sliders=False)
            else:
                self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)
                if mid == self._selected_id:
                    ctrl = self._param_controls.get(key)
                    if ctrl is not None:
                        sl, val_lbl, p = ctrl
                        step = float(p.get("step", 1.0))
                        steps_n = max(1, int(round((float(p["max"]) - float(p["min"])) / step)))
                        raw = max(0, min(steps_n, int(round((float(val) - float(p["min"])) / step))))
                        sl.setValue(raw)
                        val_lbl.setText(_fmt_param_val(p, float(val)))
                    if enabled is not None:
                        t = self._t()
                        accent = _cat_color(mid)
                        mod_on = bool(ms.get("enabled", False))
                        self.btn_mod_toggle.setText("● 已启用" if mod_on else "○ 已旁通")
                        self.btn_mod_toggle.setStyleSheet(
                            "QPushButton { color: %s; font-weight: 600; }" % (accent if mod_on else t["HELPER"])
                        )
        finally:
            self._guard = False
        return self._state

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_dirty_view", False):
            self._dirty_view = False
            self._guard = True
            try:
                self._refresh_all_views(rebuild_sliders=True)
            finally:
                self._guard = False

    def update_meters(self, meters):
        if not isinstance(meters, dict):
            return
        self._meters = meters
        if self.isVisible():
            self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)
            self._refresh_gr_display()

    def apply_theme(self, _theme_dict=None):
        self._style_well()
        self.chain_board.refresh_theme()
        for lc in self._lib_cards.values():
            lc.refresh_style()
        self._refresh_all_views(rebuild_sliders=False)
        self.gr_meter.update()
