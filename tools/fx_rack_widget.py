# -*- coding: utf-8 -*-
"""RVC Studio 可拖拽模块化效果机架 UI（支持跨 RVC 前后级自由拖放、独立开关、实时 GR 表与预设）。"""
import copy

from PySide6.QtCore import QMimeData, QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QFont, QPainter, QPen, QPixmap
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


def _module_summary(mid, mstate, gr_db=0.0):
    if not mstate.get("enabled", False):
        return "已旁通"
    if mid == "deesser":
        return "强度 %d%%" % int(round(mstate.get("amount", 0)))
    if mid == "eq":
        lc = int(round(mstate.get("low_cut_hz", 80)))
        hs = float(mstate.get("high_shelf_db", 0.0))
        return "%dHz · %+.1fdB" % (lc, hs)
    if mid == "compressor":
        if gr_db < -0.2:
            return "GR %.1f dB" % gr_db
        return "%.0fdB · %.1f:1" % (mstate.get("threshold_db", -18), mstate.get("ratio", 2.5))
    if mid == "reverb":
        return "%.1f%% · %.2fs" % (mstate.get("wet_pct", 6.0), mstate.get("decay_s", 0.22))
    if mid == "voice_sim":
        return "混合 %d%%" % int(round(mstate.get("amount", 0)))
    if mid == "limiter":
        if gr_db < -0.2:
            return "GR %.1f dB" % gr_db
        return "上限 %.1f dB" % mstate.get("ceiling_db", -0.5)
    return ""


class _GrMeterBar(QWidget):
    """实时压缩/限幅衰减条（0 dB -> -18 dB，右向左衰减显示）。"""

    def __init__(self, theme_getter, parent=None):
        super().__init__(parent)
        self._t = theme_getter
        self._gr_db = 0.0
        self.setFixedHeight(10)

    def set_gr_db(self, gr_db):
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
        p.drawRoundedRect(r, 4, 4)
        frac = min(1.0, abs(self._gr_db) / 18.0)
        if frac > 0.005:
            w = max(4.0, r.width() * frac)
            fill = QRectF(r.right() - w, r.top(), w, r.height())
            p.setBrush(QColor(t["AMBER"] if abs(self._gr_db) > 6.0 else t["GREEN"]))
            p.drawRoundedRect(fill, 4, 4)
        p.end()


class _FxNodeCard(QFrame):
    """单个可拖拽效果器积木卡（或中间固定 ⚡ RVC 核心锚点）。"""

    clicked = Signal(str)
    toggled = Signal(str)

    def __init__(self, mid, theme_getter, parent=None):
        super().__init__(parent)
        self.mid = mid
        self._t = theme_getter
        self._is_core = (mid == FX_CORE_ID)
        self._selected = False
        self._enabled = True
        self._is_pre = False
        self._master_on = True
        self._summary = "中柱锚点" if self._is_core else ""
        self._press_pos = None
        self.setObjectName("fxNodeCard")
        self.setFixedSize(84, 74)
        self.setCursor(Qt.ArrowCursor if self._is_core else Qt.OpenHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(7, 6, 7, 6)
        lay.setSpacing(2)

        top = QHBoxLayout()
        top.setSpacing(2)
        self._lbl_tag = QLabel("⚡ 核心" if self._is_core else "⋮⋮ 后级")
        self._lbl_tag.setStyleSheet("font-size: 10px; border: none; background: transparent;")
        top.addWidget(self._lbl_tag)
        top.addStretch(1)
        if not self._is_core:
            self._btn_pwr = QPushButton("●")
            self._btn_pwr.setFixedSize(16, 16)
            self._btn_pwr.setCursor(Qt.PointingHandCursor)
            self._btn_pwr.setToolTip("点击开关此效果器")
            self._btn_pwr.clicked.connect(lambda: self.toggled.emit(self.mid))
            top.addWidget(self._btn_pwr)
        else:
            self._btn_pwr = None
        lay.addLayout(top)

        title = "RVC 核心" if self._is_core else FX_SPECS[mid]["short"]
        self._lbl_name = QLabel(title)
        self._lbl_name.setStyleSheet("font-size: 12px; font-weight: 700; border: none; background: transparent;")
        lay.addWidget(self._lbl_name)

        self._lbl_sub = QLabel(self._summary)
        self._lbl_sub.setStyleSheet("font-size: 10px; border: none; background: transparent;")
        lay.addWidget(self._lbl_sub)
        self.refresh_style()

    def set_visual(self, selected, enabled, is_pre, master_on, summary):
        self._selected = bool(selected)
        self._enabled = bool(enabled)
        self._is_pre = bool(is_pre)
        self._master_on = bool(master_on)
        self._summary = summary or ""
        if not self._is_core:
            self._lbl_tag.setText("⋮⋮ 前级" if self._is_pre else "⋮⋮ 后级")
        self._lbl_sub.setText(self._summary)
        self.refresh_style()

    def refresh_style(self):
        t = self._t()
        if self._is_core:
            self.setStyleSheet(
                "QFrame#fxNodeCard { background: %s; border: 1px solid %s; border-radius: 10px; }"
                % (t["SEL_BG"], t["SEL_BD"])
            )
            self._lbl_tag.setStyleSheet("font-size: 10px; color: %s; border: none; background: transparent;" % t["SEL_FG"])
            self._lbl_name.setStyleSheet("font-size: 12px; font-weight: 700; color: %s; border: none; background: transparent;" % t["SEL_FG"])
            self._lbl_sub.setStyleSheet("font-size: 10px; color: %s; border: none; background: transparent;" % t["SEL_FG"])
            return

        active = self._enabled and self._master_on
        bg = t["CARD"] if active else t["SUBTILE"]
        bd = t["GREEN"] if (self._selected and active) else (t["INK"] if self._selected else (t["BORDER_HI"] if active else t["SUB_BD"]))
        bw = 2 if self._selected else 1
        self.setStyleSheet(
            "QFrame#fxNodeCard { background: %s; border: %dpx solid %s; border-radius: 10px; }"
            % (bg, bw, bd)
        )
        tag_c = t["AMBER"] if (self._is_pre and active) else t["HELPER"]
        name_c = t["INK"] if active else t["HELPER"]
        sub_c = t["SECOND"] if active else t["HELPER"]
        self._lbl_tag.setStyleSheet("font-size: 10px; font-weight: 600; color: %s; border: none; background: transparent;" % tag_c)
        self._lbl_name.setStyleSheet("font-size: 12px; font-weight: 700; color: %s; border: none; background: transparent;" % name_c)
        self._lbl_sub.setStyleSheet("font-size: 10px; color: %s; border: none; background: transparent;" % sub_c)
        if self._btn_pwr is not None:
            pwr_c = t["GREEN"] if active else t["DIS_BG"]
            self._btn_pwr.setText("●" if self._enabled else "○")
            self._btn_pwr.setStyleSheet(
                "QPushButton { border: none; background: transparent; color: %s; font-size: 12px; padding: 0; }"
                % pwr_c
            )

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._press_pos = ev.position().toPoint()
            if not self._is_core:
                self.clicked.emit(self.mid)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._is_core or self._press_pos is None or not (ev.buttons() & Qt.LeftButton):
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
        p = QPainter(ghost)
        p.setOpacity(0.84)
        p.drawPixmap(0, 0, pm)
        p.end()
        drag.setPixmap(ghost)
        drag.setHotSpot(QPoint(pm.width() // 2, pm.height() // 2))
        drag.exec(Qt.MoveAction)


class _FxChainBoard(QWidget):
    """横向信号流拖放轨道：实时计算落点、绘制插入高亮线、并自动约束仅限后级模块。"""

    reordered = Signal(list, str)
    node_selected = Signal(str)
    node_toggled = Signal(str)

    def __init__(self, theme_getter, parent=None):
        super().__init__(parent)
        self._t = theme_getter
        self._order = list(DEFAULT_ORDER)
        self._cards = {}
        self._arrows = []
        self._drop_x = None
        self._drop_warn = False
        self.setObjectName("transparentBox")
        self.setAcceptDrops(True)
        self.setMinimumHeight(86)

        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(2, 6, 2, 6)
        self._lay.setSpacing(1)

        for mid in DEFAULT_ORDER:
            c = _FxNodeCard(mid, theme_getter, self)
            c.clicked.connect(self.node_selected.emit)
            c.toggled.connect(self.node_toggled.emit)
            self._cards[mid] = c
        self._rebuild_layout()

    def _rebuild_layout(self):
        while self._lay.count():
            item = self._lay.takeAt(0)
            w = item.widget()
            if w is not None and w not in self._cards.values():
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._arrows = []
        t = self._t()
        for idx, mid in enumerate(self._order):
            if idx > 0:
                ar = QLabel("→", self)
                ar.setAlignment(Qt.AlignCenter)
                ar.setFixedWidth(10)
                ar.setStyleSheet("color: %s; font-size: 11px; border: none; background: transparent;" % t["HELPER"])
                self._lay.addWidget(ar)
                self._arrows.append(ar)
            self._lay.addWidget(self._cards[mid])
        self._lay.addStretch(1)

    def sync_order_and_cards(self, state, selected_id, meters=None):
        meters = meters or {}
        order = normalize_order(state.get("order"))
        if order != self._order:
            self._order = list(order)
            self._rebuild_layout()
        core_idx = self._order.index(FX_CORE_ID)
        master_on = bool(state.get("master_enabled", True))
        mods = state.get("modules", {})
        for idx, mid in enumerate(self._order):
            card = self._cards[mid]
            if mid == FX_CORE_ID:
                card.set_visual(False, True, False, master_on, "前 %d · 后 %d" % (core_idx, len(self._order) - core_idx - 1))
                continue
            ms = mods.get(mid, {})
            gr = 0.0
            if mid == "compressor":
                gr = float(meters.get("compressor_gr_db", 0.0))
            elif mid == "limiter":
                gr = float(meters.get("limiter_gr_db", 0.0))
            card.set_visual(
                selected=(mid == selected_id),
                enabled=bool(ms.get("enabled", False)),
                is_pre=(idx < core_idx),
                master_on=master_on,
                summary=_module_summary(mid, ms, gr_db=gr),
            )

    def refresh_theme(self):
        t = self._t()
        for ar in self._arrows:
            ar.setStyleSheet("color: %s; font-size: 11px; border: none; background: transparent;" % t["HELPER"])
        for c in self._cards.values():
            c.refresh_style()
        self.update()

    def _compute_drop_slot(self, mid, x_pos):
        rest = [m for m in self._order if m != mid]
        # 按其他卡片中心点确定插入位置
        slot = len(rest)
        for idx, m in enumerate(rest):
            c = self._cards[m]
            if x_pos < c.geometry().center().x():
                slot = idx
                break
        core_idx = rest.index(FX_CORE_ID)
        warned = False
        if not FX_SPECS[mid]["allow_pre"] and slot <= core_idx:
            slot = core_idx + 1
            warned = True
        # 计算视觉竖线 X 坐标
        if slot == 0:
            line_x = max(4, self._cards[rest[0]].geometry().left() - 3)
        elif slot >= len(rest):
            line_x = self._cards[rest[-1]].geometry().right() + 4
        else:
            left_c = self._cards[rest[slot - 1]].geometry()
            right_c = self._cards[rest[slot]].geometry()
            line_x = (left_c.right() + right_c.left()) // 2
        return rest, slot, line_x, warned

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
        _, _, line_x, warned = self._compute_drop_slot(mid, int(ev.position().x()))
        self._drop_x = line_x
        self._drop_warn = warned
        self.update()
        ev.acceptProposedAction()

    def dragLeaveEvent(self, _ev):
        self._drop_x = None
        self._drop_warn = False
        self.update()

    def dropEvent(self, ev):
        self._drop_x = None
        self._drop_warn = False
        self.update()
        if not ev.mimeData().hasFormat(_MIME_FX_ID):
            ev.ignore()
            return
        mid = bytes(ev.mimeData().data(_MIME_FX_ID)).decode("utf-8", errors="ignore")
        if mid not in FX_SPECS:
            ev.ignore()
            return
        rest, slot, _, warned = self._compute_drop_slot(mid, int(ev.position().x()))
        new_order = list(rest)
        new_order.insert(slot, mid)
        new_order = normalize_order(new_order)
        hint = (
            "「%s」仅支持放在 RVC 后级（带混响/听感进 RVC 会影响音高识别），已自动贴靠后级首位"
            % FX_SPECS[mid]["name"]
            if warned else ""
        )
        ev.acceptProposedAction()
        if new_order != self._order or hint:
            self.reordered.emit(new_order, hint)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._drop_x is None:
            return
        t = self._t()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        col = QColor(t["AMBER"] if self._drop_warn else t["GREEN"])
        p.setPen(QPen(col, 3, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(self._drop_x, 8, self._drop_x, self.height() - 8)
        p.end()


class FxRackPage(QScrollArea):
    """独立「效果机架」页面：顶部总控与预设 + 中部跨 RVC 可拖拽积木链 + 底部精细调参面板。"""

    state_changed = Signal(dict)

    def __init__(self, theme_getter, card_factory, slider_factory=None, parent=None):
        super().__init__(parent)
        self._t = theme_getter
        self._card_factory = card_factory
        self._slider_factory = slider_factory
        self._state = default_rack_state()
        self._selected_id = "compressor"
        self._guard = False
        self._meters = {"compressor_gr_db": 0.0, "limiter_gr_db": 0.0}
        self._param_controls = {}

        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(20, 14, 20, 20)
        lay.setSpacing(14)

        # 1. 顶部总控与机架预设卡片
        c_top, l_top = card_factory("效果机架", "拖拽积木自由排布前级 / 后级顺序 · 0 ms 额外延迟 · 实时热生效")
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.btn_master = QPushButton("● 机架已启用")
        self.btn_master.setObjectName("ghost")
        self.btn_master.setCursor(Qt.PointingHandCursor)
        self.btn_master.setToolTip("一键旁通全部机架效果，快速 A/B 对比裸 RVC 与润色后听感")
        self.btn_master.clicked.connect(self._toggle_master)
        top_row.addWidget(self.btn_master)

        top_row.addStretch(1)
        lbl_p = QLabel("机架预设")
        lbl_p.setObjectName("sectionHint")
        top_row.addWidget(lbl_p)
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(240)
        for pk, pv in FX_PRESETS.items():
            self.preset_combo.addItem(pv["label"], pk)
        top_row.addWidget(self.preset_combo)

        btn_apply_p = QPushButton("应用预设")
        btn_apply_p.setObjectName("ghost")
        btn_apply_p.setCursor(Qt.PointingHandCursor)
        btn_apply_p.clicked.connect(self._apply_selected_preset)
        top_row.addWidget(btn_apply_p)

        btn_reset_all = QPushButton("恢复默认")
        btn_reset_all.setObjectName("ghost")
        btn_reset_all.setCursor(Qt.PointingHandCursor)
        btn_reset_all.clicked.connect(self._reset_all)
        top_row.addWidget(btn_reset_all)
        l_top.addLayout(top_row)
        lay.addWidget(c_top)

        # 2. 横向可拖拽信号流轨道卡片
        c_chain, l_chain = card_factory(
            "信号流链（按住效果块左右拖拽）",
            "⚡ RVC 核心左侧为前级（修干声），右侧为后级（润成品）；点击块右上角圆点可单独开关",
        )
        chain_scroll = QScrollArea()
        chain_scroll.setObjectName("transparentBox")
        chain_scroll.viewport().setObjectName("transparentBox")
        chain_scroll.setWidgetResizable(True)
        chain_scroll.setFrameShape(QFrame.NoFrame)
        chain_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        chain_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        chain_scroll.setFixedHeight(90)
        self.chain_board = _FxChainBoard(theme_getter, self)
        self.chain_board.reordered.connect(self._on_board_reordered)
        self.chain_board.node_selected.connect(self._select_module)
        self.chain_board.node_toggled.connect(self._toggle_module)
        chain_scroll.setWidget(self.chain_board)
        l_chain.addWidget(chain_scroll)

        self.lbl_chain_hint = QLabel("提示：把「轻压缩」或「音色 EQ」拖到 ⚡ RVC 核心左边即可作为前级修音；「房间混响」仅支持后级。")
        self.lbl_chain_hint.setObjectName("sectionHint")
        self.lbl_chain_hint.setWordWrap(True)
        l_chain.addWidget(self.lbl_chain_hint)
        lay.addWidget(c_chain)

        # 3. 选中模块精调面板卡片
        c_insp, l_insp = card_factory("模块参数", "点击上方任意效果块展开精调滑块")
        self._build_inspector(l_insp)
        lay.addWidget(c_insp)

        lay.addStretch(1)
        self.setWidget(inner)
        self._refresh_all_views()

    def _build_inspector(self, parent_lay):
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self.lbl_insp_name = QLabel("人声轻压缩")
        self.lbl_insp_name.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        hdr.addWidget(self.lbl_insp_name)
        self.lbl_insp_pos = QLabel("后级 · 第 3 位")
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

        btn_mod_reset = QPushButton("重置本块")
        btn_mod_reset.setObjectName("ghost")
        btn_mod_reset.setCursor(Qt.PointingHandCursor)
        btn_mod_reset.clicked.connect(self._reset_selected_module)
        hdr.addWidget(btn_mod_reset)
        parent_lay.addLayout(hdr)

        self.lbl_insp_tip = QLabel("")
        self.lbl_insp_tip.setObjectName("sectionHint")
        self.lbl_insp_tip.setWordWrap(True)
        parent_lay.addWidget(self.lbl_insp_tip)

        self._gr_row = QWidget()
        self._gr_row.setObjectName("transparentBox")
        gr_lay = QHBoxLayout(self._gr_row)
        gr_lay.setContentsMargins(0, 2, 0, 2)
        gr_lay.setSpacing(10)
        lbl_gr = QLabel("实时压缩/衰减 (GR)")
        lbl_gr.setObjectName("sectionHint")
        gr_lay.addWidget(lbl_gr)
        self.gr_meter = _GrMeterBar(self._t, self._gr_row)
        gr_lay.addWidget(self.gr_meter, 1)
        self.lbl_gr_val = QLabel("0.0 dB")
        self.lbl_gr_val.setFixedWidth(56)
        self.lbl_gr_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_gr_val.setObjectName("sectionHint")
        gr_lay.addWidget(self.lbl_gr_val)
        parent_lay.addWidget(self._gr_row)

        self._params_host = QWidget()
        self._params_host.setObjectName("transparentBox")
        self._params_grid = QGridLayout(self._params_host)
        self._params_grid.setContentsMargins(0, 4, 0, 0)
        self._params_grid.setHorizontalSpacing(24)
        self._params_grid.setVerticalSpacing(14)
        parent_lay.addWidget(self._params_host)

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
        spec = FX_SPECS[mid]
        ms = self._state["modules"][mid]
        for idx, p in enumerate(spec["params"]):
            box = QWidget(self._params_host)
            box.setObjectName("transparentBox")
            vl = QVBoxLayout(box)
            vl.setContentsMargins(0, 0, 0, 0)
            vl.setSpacing(6)
            hl = QHBoxLayout()
            hl.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(p["label"])
            lbl.setStyleSheet("font-size: 12px; font-weight: 500; background: transparent;")
            val_lbl = QLabel(_fmt_param_val(p, ms.get(p["key"], p["default"])))
            val_lbl.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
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

    def _refresh_all_views(self, rebuild_sliders=True):
        t = self._t()
        master_on = bool(self._state.get("master_enabled", True))
        self.btn_master.setText("● 机架已启用" if master_on else "○ 机架已旁通")
        self.btn_master.setStyleSheet(
            "QPushButton { color: %s; font-weight: 600; }" % (t["GREEN"] if master_on else t["HELPER"])
        )
        self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)

        mid = self._selected_id
        spec = FX_SPECS[mid]
        ms = self._state["modules"][mid]
        order = self._state["order"]
        idx = order.index(mid)
        core_idx = order.index(FX_CORE_ID)
        if idx < core_idx:
            pos_txt = "前级 · 第 %d 位（进 RVC 前）" % (idx + 1)
        else:
            pos_txt = "后级 · 第 %d 位（出 RVC 后）" % (idx - core_idx)
        self.lbl_insp_name.setText(spec["name"])
        self.lbl_insp_pos.setText(pos_txt)
        self.lbl_insp_tip.setText(spec["tip"])
        mod_on = bool(ms.get("enabled", False))
        self.btn_mod_toggle.setText("● 已启用" if mod_on else "○ 已旁通")
        self.btn_mod_toggle.setStyleSheet(
            "QPushButton { color: %s; font-weight: 600; }" % (t["GREEN"] if mod_on else t["HELPER"])
        )
        can_left = (idx > 0) and (spec["allow_pre"] or idx > core_idx + 1)
        can_right = idx < len(order) - 1
        self.btn_move_l.setEnabled(can_left)
        self.btn_move_r.setEnabled(can_right)
        self._gr_row.setVisible(mid in ("compressor", "limiter"))
        if rebuild_sliders:
            self._guard = True
            try:
                self._rebuild_inspector_sliders()
            finally:
                self._guard = False
        self._refresh_gr_display()

    def _refresh_gr_display(self):
        mid = self._selected_id
        if mid == "compressor":
            gr = float(self._meters.get("compressor_gr_db", 0.0))
        elif mid == "limiter":
            gr = float(self._meters.get("limiter_gr_db", 0.0))
        else:
            gr = 0.0
        self.gr_meter.set_gr_db(gr)
        self.lbl_gr_val.setText("%.1f dB" % gr)

    def _on_param_slider(self, mid, spec, raw, val_lbl):
        val = float(spec["min"]) + float(raw) * float(spec.get("step", 1.0))
        val = max(float(spec["min"]), min(float(spec["max"]), val))
        val_lbl.setText(_fmt_param_val(spec, val))
        if self._guard:
            return
        self._state["modules"][mid][spec["key"]] = val
        # 用户手动拖动参数时若模块原本旁通，保持用户明确意图（不强制打开），仅更新数值与摘要
        self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)
        self._emit_state()

    def _select_module(self, mid):
        if mid not in FX_SPECS or mid == self._selected_id:
            return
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

    def _on_board_reordered(self, new_order, hint):
        self._state["order"] = normalize_order(new_order)
        if hint:
            self.lbl_chain_hint.setText(hint)
        else:
            self.lbl_chain_hint.setText("已更新信号流顺序并实时热生效（拖至 ⚡ RVC 核心左侧为前级，右侧为后级）。")
        self._refresh_all_views(rebuild_sliders=False)
        self._emit_state()

    def _shift_selected(self, delta):
        mid = self._selected_id
        order = list(self._state["order"])
        idx = order.index(mid)
        target = idx + int(delta)
        if target < 0 or target >= len(order):
            return
        # 直接跨过 rvc_core 时保持合理移动
        order.pop(idx)
        order.insert(target, mid)
        fixed = normalize_order(order)
        if fixed == self._state["order"]:
            if not FX_SPECS[mid]["allow_pre"]:
                self.lbl_chain_hint.setText("「%s」仅支持放在 RVC 后级。" % FX_SPECS[mid]["name"])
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
        self.lbl_chain_hint.setText("已应用机架预设：%s" % preset["label"])
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _reset_selected_module(self):
        mid = self._selected_id
        spec = FX_SPECS[mid]
        m = {"enabled": bool(spec["default_enabled"])}
        for p in spec["params"]:
            m[p["key"]] = float(p["default"])
        self._state["modules"][mid] = m
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def _reset_all(self):
        self._state = default_rack_state()
        self.lbl_chain_hint.setText("已恢复默认效果链与参数。")
        self._refresh_all_views(rebuild_sliders=True)
        self._emit_state()

    def get_state(self):
        return copy.deepcopy(self._state)

    def set_state(self, raw_state, silent=True):
        self._state = normalize_state(raw_state)
        self._guard = True
        try:
            self._refresh_all_views(rebuild_sliders=True)
        finally:
            self._guard = False
        if not silent:
            self._emit_state()

    def update_meters(self, meters):
        if not isinstance(meters, dict):
            return
        self._meters = meters
        if self.isVisible():
            self.chain_board.sync_order_and_cards(self._state, self._selected_id, self._meters)
            self._refresh_gr_display()

    def apply_theme(self, _theme_dict=None):
        self.chain_board.refresh_theme()
        self._refresh_all_views(rebuild_sliders=False)
        self.gr_meter.update()
