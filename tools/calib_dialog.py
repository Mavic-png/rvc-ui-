# -*- coding: utf-8 -*-
"""RVC Studio 声线智能校准工作室（PySide6 精致圆角弹窗，支持实时录音、参考原声拖放与 3 组方案 A/B 试听）。"""
import os
import threading

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from tools import calibrator as cal

AUDIO_FILTER = "音频/视频文件 (*.wav *.flac *.mp3 *.ogg *.m4a *.aac *.wma *.mp4 *.mkv *.webm);;全部文件 (*.*)"
CALIB_PROMPTS = (
    ("日常通用", "你好呀，今天天气真不错，晚上一起去语音房试试声线吧。"),
    ("温柔慢聊", "微风吹过树梢，夕阳洒在湖面上，听起来是不是很温柔呢？"),
    ("清脆活力", "哈喽大家好，欢迎来到我的频道，喜欢的话记得点个关注哦！"),
)


class CalibRecordWorker(QThread):
    level = Signal(float, float)
    finished_ok = Signal(object, int)
    failed = Signal(str)

    def __init__(self, duration_sec, hostapi, device_name, parent=None, asio_input_channel=None):
        super().__init__(parent)
        self.duration_sec = float(duration_sec)
        self.hostapi = hostapi
        self.device_name = device_name
        self.asio_input_channel = asio_input_channel
        self._stop_ev = threading.Event()

    def request_stop(self):
        self._stop_ev.set()

    def run(self):
        try:
            wav, sr = cal.record_mic_clip(
                duration_sec=self.duration_sec,
                hostapi_name=self.hostapi,
                device_name=self.device_name,
                asio_input_channel=self.asio_input_channel,
                on_level=lambda r, t: self.level.emit(float(r), float(t)),
                stop_event=self._stop_ev,
            )
            self.finished_ok.emit(wav, int(sr))
        except Exception as exc:
            self.failed.emit(str(exc))


_ORPHAN_CALIB_WORKERS = []


class CalibRunWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, engine, pth_path, index_path, user_wav, user_sr,
                 ref_path, target_hint, rvc_dir, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.pth_path = pth_path
        self.index_path = index_path
        self.user_wav = user_wav
        self.user_sr = int(user_sr)
        self.ref_path = ref_path
        self.target_hint = target_hint
        self.rvc_dir = rvc_dir
        self._cancel_ev = threading.Event()

    def request_stop(self):
        self._cancel_ev.set()

    def _ensure_rvc(self):
        """复用已加载且匹配当前模型与设备的 FastRVC，否则按当前推理设备安全加载一份。"""
        from configs.config import Config
        from tools.fast_rtrvc import FastRVC

        eng = self.engine
        cfg = getattr(eng, "rvc_config", None) or getattr(eng, "config", None) if eng is not None else None
        if cfg is None:
            cfg = Config()
        cur_rvc = getattr(eng, "rvc", None) if eng is not None else None
        # 1227 的合成器与 Studio 离线转换、校准接口不兼容，不传递实时缓存。
        if getattr(cur_rvc, "native_1227", False):
            cur_rvc = None
        pth_norm = os.path.normcase(os.path.abspath(self.pth_path))
        idx_norm = os.path.normcase(os.path.abspath(self.index_path)) if self.index_path else ""
        if cur_rvc is not None and getattr(cur_rvc, "pth_path", ""):
            same_dev = str(getattr(cur_rvc, "device", "")) == str(getattr(cfg, "device", ""))
            same_pth = os.path.normcase(os.path.abspath(cur_rvc.pth_path)) == pth_norm
            cur_idx = getattr(cur_rvc, "_index_bundle", None)
            cur_idx_p = os.path.normcase(os.path.abspath(cur_idx.path)) if (cur_idx and cur_idx.path) else ""
            if same_dev and same_pth and (not idx_norm or cur_idx_p == idx_norm):
                return cur_rvc, False
        self.progress.emit(4, "正在加载当前声线模型…")
        if eng is not None and hasattr(eng, "_activate_cuda_device"):
            eng._activate_cuda_device(cfg.device)
        has_idx = bool(self.index_path and os.path.isfile(self.index_path))
        rvc = FastRVC(
            0, 0.0, self.pth_path, self.index_path if has_idx else "",
            0.25 if has_idx else 0.0, cfg, last_rvc=cur_rvc,
        )
        return rvc, True

    def run(self):
        rvc = None
        loaded_new = False
        try:
            if self._cancel_ev.is_set():
                raise RuntimeError("已取消声线校准")
            ref_wav, ref_sr = None, None
            if self.ref_path:
                self.progress.emit(3, "读取模型参考原声…")
                ref_wav, ref_sr = cal.load_audio_mono(self.ref_path, target_sr=48000, rvc_dir=self.rvc_dir)
            if self._cancel_ev.is_set():
                raise RuntimeError("已取消声线校准")
            rvc, loaded_new = self._ensure_rvc()
            if self._cancel_ev.is_set():
                raise RuntimeError("已取消声线校准")
            res = cal.run_calibration(
                rvc,
                self.user_wav,
                self.user_sr,
                ref_wav=ref_wav,
                ref_sr=ref_sr,
                target_hint=self.target_hint,
                has_index=bool(self.index_path and os.path.isfile(self.index_path)),
                progress_cb=lambda p, m: self.progress.emit(int(p), str(m)),
                cancel_event=self._cancel_ev,
            )
            if self._cancel_ev.is_set():
                raise RuntimeError("已取消声线校准")
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit("%s: %s" % (type(exc).__name__, exc))
        finally:
            if loaded_new and rvc is not None:
                try:
                    from rvc_engine import VoiceEngine
                    from tools.studio_runtime.cuda_graph import empty_cuda_cache_safely

                    cur_rvc = getattr(self.engine, "rvc", None) if self.engine is not None else None
                    VoiceEngine._release_old_rvc(rvc, cur_rvc)
                    empty_cuda_cache_safely(getattr(rvc, "device", None))
                except Exception:
                    pass


class _RefDropBox(QFrame):
    """支持直接拖入模型参考原声（WAV/MP3/FLAC/MP4）的圆角投递区。"""

    file_dropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("calibDrop")
        self.setAcceptDrops(True)

    def _set_drag(self, on):
        self.setProperty("drag", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event):
        md = event.mimeData()
        if md and md.hasUrls():
            for u in md.urls():
                if u.isLocalFile() and os.path.isfile(u.toLocalFile()):
                    self._set_drag(True)
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragLeaveEvent(self, event):
        self._set_drag(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._set_drag(False)
        md = event.mimeData()
        if md and md.hasUrls():
            for u in md.urls():
                p = u.toLocalFile()
                if p and os.path.isfile(p):
                    self.file_dropped.emit(p)
                    event.acceptProposedAction()
                    return
        event.ignore()


class CalibrationDialog(QDialog):
    """声线智能校准工作室弹窗：录音 -> (可选)参考原声 -> 秒算 -> 3 组方案 A/B 试听 -> 一键应用。"""

    _play_done = Signal(str, str)

    def __init__(self, studio, pth_path, index_path, model_display, category="", dark=False,
                 cached_user=None, cache_root=None):
        super().__init__(studio)
        self._play_done.connect(self._on_play_finished)
        self.studio = studio
        self.pth_path = pth_path
        self.index_path = index_path
        self.model_display = model_display
        self.category = category
        self._drag_pos = None
        self._rec_worker = None
        self._run_worker = None
        self._rec_busy = False
        self._run_busy = False
        self._live_workers = []
        self._user_wav = None
        self._user_sr = 48000
        self._user_label = ""
        self._ref_path = ""
        self._ref_invalid = False
        install_dir = getattr(studio, "_app_install_dir", lambda: "")() or os.path.dirname(os.path.dirname(__file__))
        self._store = cal.CalibrationStore(install_dir, pth_path, cache_root)
        self._result = None
        self._selected_id = "rec"
        self._playing_key = ""
        self._preset_cards = {}
        self._preset_play_btns = {}

        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setModal(True)
        self.setObjectName("winRoot")
        self.setFixedWidth(724)
        self.setMaximumHeight(820)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        self._dark_shadow = bool(dark)
        shell = QFrame()
        shell.setObjectName("trayShell")
        slay = QVBoxLayout(shell)
        slay.setContentsMargins(20, 16, 20, 16)
        slay.setSpacing(12)
        outer.addWidget(shell)

        # ---- 顶栏 ----
        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("✦  声线智能校准")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        mdl_pill = QLabel(model_display or os.path.basename(pth_path))
        mdl_pill.setObjectName("statusPill")
        mdl_pill.setProperty("state", "standby")
        b_cls = QPushButton("×")
        b_cls.setObjectName("winClose")
        b_cls.setFixedSize(26, 24)
        b_cls.setCursor(Qt.PointingHandCursor)
        b_cls.clicked.connect(self.reject)
        head.addWidget(title)
        head.addWidget(mdl_pill)
        head.addStretch(1)
        head.addWidget(b_cls)
        slay.addLayout(head)

        sub = QLabel("分析你的麦克风与发声特点，对照目标模型声学特征秒算推荐参数，并生成 3 组试听方案供 AB 对比")
        sub.setObjectName("sectionHint")
        sub.setWordWrap(True)
        slay.addWidget(sub)

        # ---- 可滚动主体 ----
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        body_w = QWidget()
        body_w.setObjectName("transparentBox")
        body_w.setMaximumWidth(654)
        self._body = QVBoxLayout(body_w)
        self._body.setContentsMargins(0, 0, 8, 0)
        self._body.setSpacing(9)
        scroll.setWidget(body_w)
        self._scroll = scroll
        slay.addWidget(scroll, 1)

        self._build_step1_mic()
        self._build_step2_ref()
        self._build_action_bar()
        self._build_step3_results()
        self._build_footer(slay)
        self._restore_inputs(cached_user)
        self.chk_keep_dry.toggled.connect(self._keep_dry_changed)
        self._sync_controls()
        self.resize(self.width(), 550)

    def _restore_inputs(self, cached_user):
        try:
            saved = self._store.load_dry()
            if saved is not None:
                self.chk_keep_dry.setChecked(True)
                if not cached_user:
                    cached_user = (*saved, "✓ 已恢复本地干声（%.1f 秒）" % (saved[0].size / saved[1]))
        except (OSError, RuntimeError, ValueError):
            self.lbl_rec_stat.setText("本地干声无法读取，请清除后重新录制")
        if cached_user and cached_user[0] is not None and np.asarray(cached_user[0]).size > 0:
            self._user_wav = cached_user[0]
            self._user_sr = int(cached_user[1])
            self._user_label = str(cached_user[2] or "")
            dur = self._user_wav.size / float(max(1, self._user_sr))
            self.lbl_rec_stat.setText(
                self._user_label or ("✓ 已自动载入上次干声（%.1f 秒），可直接校准或点左键重录" % dur)
            )
            self.btn_rec.setText("●  重新录制 6 秒")
            self.lbl_prog.setText("已沿用上次录制的干声，一键点击「开始声线校准」即可对比当前模型")
        try:
            path = self._store.load_reference()
        except (OSError, ValueError):
            self._show_reference("", invalid=True)
        else:
            self._show_reference(path)

    def user_audio_cache(self):
        if self._user_wav is None or np.asarray(self._user_wav).size == 0:
            return None
        return (self._user_wav, int(self._user_sr), self._user_label or self.lbl_rec_stat.text())

    def _next_prompt(self):
        self._prompt_idx = (self._prompt_idx + 1) % len(CALIB_PROMPTS)
        tag, txt = CALIB_PROMPTS[self._prompt_idx]
        self.lbl_prompt_tag.setText(tag)
        self.lbl_prompt_text.setText("「%s」" % txt)


    def _make_wave_pill(self):
        # 复用主程序的 SmoothWavePill 保持完全一致的动态声纹视觉
        cls = type(getattr(self.studio, "hero_wave_pill", None))
        if cls is not None and cls.__name__ == "SmoothWavePill":
            w = cls(height=34)
            w.setFixedWidth(136)
            return w
        w = QFrame()
        w.setObjectName("subTile")
        w.setFixedSize(136, 34)
        return w

    def _build_step1_mic(self):
        box = QFrame()
        box.setObjectName("subTile")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(14, 11, 14, 11)
        lay.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        t = QLabel("① 采集你的原声")
        t.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        self.lbl_rec_stat = QLabel("先保持 1 秒安静测底噪，再自然朗读下方句子")
        self.lbl_rec_stat.setObjectName("sectionHint")
        self.lbl_rec_stat.setTextFormat(Qt.PlainText)
        self.lbl_rec_stat.setWordWrap(True)
        top.addWidget(t)
        top.addWidget(self.lbl_rec_stat, 1)
        lay.addLayout(top)

        self._prompt_idx = 0
        pbox = QFrame()
        pbox.setObjectName("calibPrompt")
        pl = QHBoxLayout(pbox)
        pl.setContentsMargins(10, 7, 8, 7)
        pl.setSpacing(8)
        self.lbl_prompt_tag = QLabel(CALIB_PROMPTS[0][0])
        self.lbl_prompt_tag.setObjectName("calibBadge")
        self.lbl_prompt_text = QLabel("「%s」" % CALIB_PROMPTS[0][1])
        self.lbl_prompt_text.setStyleSheet("font-size: 12.5px; font-weight: 600;")
        self.lbl_prompt_text.setWordWrap(True)
        self.lbl_prompt_text.setToolTip("覆盖全部基础元音与常见齿音，用平时聊天的语速自然读完即可")
        b_next = QPushButton("换一句")
        b_next.setObjectName("ghost")
        b_next.setStyleSheet("padding: 3px 8px; font-size: 10.5px;")
        b_next.setCursor(Qt.PointingHandCursor)
        b_next.clicked.connect(self._next_prompt)
        pl.addWidget(self.lbl_prompt_tag)
        pl.addWidget(self.lbl_prompt_text, 1)
        pl.addWidget(b_next)
        lay.addWidget(pbox)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.wave_pill = self._make_wave_pill()
        self.btn_rec = QPushButton("●  录制 6 秒干声")
        self.btn_rec.setObjectName("primary")
        self.btn_rec.setStyleSheet("padding: 7px 14px; border-radius: 9px; font-size: 12px;")
        self.btn_rec.setCursor(Qt.PointingHandCursor)
        self.btn_rec.clicked.connect(self._toggle_record)

        self.btn_play_dry = QPushButton("▶ 原声")
        self.btn_play_dry.setObjectName("ghost")
        self.btn_play_dry.setCursor(Qt.PointingHandCursor)
        self.btn_play_dry.clicked.connect(self._play_user_dry)

        self.btn_imp_user = QPushButton("导入录音")
        self.btn_imp_user.setObjectName("ghost")
        self.btn_imp_user.setCursor(Qt.PointingHandCursor)
        self.btn_imp_user.setToolTip("也可直接导入一段你自己的干声录音（WAV/MP3/FLAC）")
        self.btn_imp_user.clicked.connect(self._import_user_audio)

        row.addWidget(self.wave_pill)
        row.addWidget(self.btn_rec)
        row.addWidget(self.btn_play_dry)
        row.addWidget(self.btn_imp_user)
        row.addStretch(1)
        lay.addLayout(row)
        keep = QHBoxLayout()
        self.chk_keep_dry = QCheckBox("重启后保留干声")
        self.chk_keep_dry.setToolTip("只在本机保存最近一次干声。取消勾选后删除本地副本，当前会话仍可复用。")
        keep.addWidget(self.chk_keep_dry)
        note = QLabel("勾选后仅存本机，最多 7 秒，可跨模型复用")
        note.setObjectName("sectionHint")
        keep.addWidget(note)
        keep.addStretch(1)
        self.btn_clear_dry = QPushButton("清除干声")
        self.btn_clear_dry.setObjectName("ghost")
        self.btn_clear_dry.setCursor(Qt.PointingHandCursor)
        self.btn_clear_dry.setToolTip("清除本次会话和本机保存的干声，不删除导入的原文件")
        self.btn_clear_dry.clicked.connect(self._clear_dry)
        keep.addWidget(self.btn_clear_dry)
        lay.addLayout(keep)
        self._body.addWidget(box)

    def _build_step2_ref(self):
        box = _RefDropBox(self)
        box.file_dropped.connect(self._set_ref_path)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(14, 11, 14, 11)
        lay.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        t = QLabel("② 模型原声参考")
        t.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        badge = QLabel("可选 · 按模型记住路径")
        badge.setObjectName("calibBadge")
        top.addWidget(t)
        top.addWidget(badge)
        top.addStretch(1)
        self.btn_pick_ref = QPushButton("选择参考音频")
        self.btn_pick_ref.setObjectName("ghost")
        self.btn_pick_ref.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        self.btn_pick_ref.setCursor(Qt.PointingHandCursor)
        self.btn_pick_ref.clicked.connect(self._pick_ref_audio)
        self.btn_play_ref = QPushButton("▶ 听参考")
        self.btn_play_ref.setObjectName("ghost")
        self.btn_play_ref.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        self.btn_play_ref.setCursor(Qt.PointingHandCursor)
        self.btn_play_ref.setVisible(False)
        self.btn_play_ref.clicked.connect(self._play_ref_audio)
        self.btn_clr_ref = QPushButton("清除")
        self.btn_clr_ref.setObjectName("ghost")
        self.btn_clr_ref.setStyleSheet("padding: 4px 9px; font-size: 11px;")
        self.btn_clr_ref.setCursor(Qt.PointingHandCursor)
        self.btn_clr_ref.setVisible(False)
        self.btn_clr_ref.clicked.connect(lambda: self._set_ref_path(""))
        top.addWidget(self.btn_pick_ref)
        top.addWidget(self.btn_play_ref)
        top.addWidget(self.btn_clr_ref)
        lay.addLayout(top)

        self.lbl_ref_info = QLabel()
        self.lbl_ref_info.setObjectName("sectionHint")
        self.lbl_ref_info.setTextFormat(Qt.PlainText)
        self.lbl_ref_info.setWordWrap(True)
        lay.addWidget(self.lbl_ref_info)

        # 无参考模式下的目标声线快捷选择（按模型分类自动预选）
        self.hint_row_w = QWidget()
        self.hint_row_w.setObjectName("transparentBox")
        hrow = QHBoxLayout(self.hint_row_w)
        hrow.setContentsMargins(0, 0, 0, 0)
        hrow.setSpacing(8)
        hl = QLabel("无参考目标声线")
        hl.setObjectName("fieldLabel")
        self._hint_btns = {}
        self._hint_grp = QButtonGroup(self)
        self._hint_grp.setExclusive(True)
        seg = QFrame()
        seg.setObjectName("segBar")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(2)
        for key, label in (("female", "女声"), ("anime", "二次元/少女"), ("neutral", "中性"), ("male", "男声")):
            b = QPushButton(label)
            b.setObjectName("segBtn")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self._hint_grp.addButton(b)
            sl.addWidget(b)
            self._hint_btns[key] = b
        auto_hint = cal.guess_target_hint(self.pth_path, self.category)
        self._hint_btns.get(auto_hint, self._hint_btns["female"]).setChecked(True)
        hrow.addWidget(hl)
        hrow.addWidget(seg)
        hrow.addStretch(1)
        lay.addWidget(self.hint_row_w)
        self._body.addWidget(box)

    def _build_action_bar(self):
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_run = QPushButton("✦  开始声线校准")
        self.btn_run.setObjectName("primary")
        self.btn_run.setStyleSheet("padding: 8px 20px; border-radius: 10px; font-size: 12.5px;")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.clicked.connect(self._start_calibration)

        prog_col = QVBoxLayout()
        prog_col.setSpacing(4)
        self.lbl_prog = QLabel("完成第 ① 步录音后即可点击开始校准（GPU 约 1–3 秒）")
        self.lbl_prog.setObjectName("sectionHint")
        self.prog_bar = QProgressBar()
        self.prog_bar.setObjectName("calibProgress")
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setFixedHeight(6)
        prog_col.addWidget(self.lbl_prog)
        prog_col.addWidget(self.prog_bar)

        row.addWidget(self.btn_run)
        row.addLayout(prog_col, 1)
        self._body.addLayout(row)

    def _build_step3_results(self):
        self.res_box = QWidget()
        self.res_box.setObjectName("transparentBox")
        self.res_box.setVisible(False)
        rlay = QVBoxLayout(self.res_box)
        rlay.setContentsMargins(0, 2, 0, 0)
        rlay.setSpacing(10)

        # 3 格声学诊断卡片
        diag_row = QHBoxLayout()
        diag_row.setSpacing(8)
        self._diag_vals = {}
        for key, title in (("user", "你的自然音高"), ("target", "模型音高对齐"), ("mic", "麦克风环境")):
            tile = QFrame()
            tile.setObjectName("subTile")
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(11, 8, 11, 8)
            tl.setSpacing(2)
            lk = QLabel(title)
            lk.setObjectName("hint")
            lv = QLabel("—")
            lv.setStyleSheet("font-size: 12.5px; font-weight: 700;")
            ls = QLabel("")
            ls.setObjectName("hint")
            tl.addWidget(lk)
            tl.addWidget(lv)
            tl.addWidget(ls)
            self._diag_vals[key] = (lv, ls)
            diag_row.addWidget(tile, 1)
        rlay.addLayout(diag_row)

        # 3 组试听方案卡片容器
        head_r = QHBoxLayout()
        lbl_r = QLabel("③ 选择最顺耳的方案（点击试听即时对比）")
        lbl_r.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        head_r.addWidget(lbl_r)
        head_r.addStretch(1)
        rlay.addLayout(head_r)

        self.cards_lay = QVBoxLayout()
        self.cards_lay.setSpacing(8)
        rlay.addLayout(self.cards_lay)
        self._body.addWidget(self.res_box)

    def _build_footer(self, slay):
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.chk_apply_mic = QCheckBox("同时应用门限与输入增益")
        self.chk_apply_mic.setChecked(True)
        self.chk_apply_mic.setStyleSheet("font-size: 11.5px;")
        self.chk_apply_mic.setToolTip("取消勾选则仅应用音调、声线粗细、索引、响度融合、齿音与 EQ")
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("ghost")
        b_cancel.setCursor(Qt.PointingHandCursor)
        b_cancel.clicked.connect(self.reject)
        self.btn_apply = QPushButton("应用选中方案并保存预设")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.setStyleSheet("padding: 7px 16px; border-radius: 9px; font-size: 12px;")
        self.btn_apply.setCursor(Qt.PointingHandCursor)
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self.accept)
        foot.addWidget(self.chk_apply_mic)
        foot.addStretch(1)
        foot.addWidget(b_cancel)
        foot.addWidget(self.btn_apply)
        slay.addLayout(foot)


    # ---------- 交互逻辑 ----------
    def _current_target_hint(self):
        for k, b in self._hint_btns.items():
            if b.isChecked():
                return k
        return "female"

    def _reap_worker(self, w):
        """仅在 Qt 确认 QThread::run() 彻底退出（finished 信号）后才回收对象，杜绝 0xC0000409 闪退。"""
        if w is None:
            return
        try:
            w.wait(500)
        except Exception:
            pass
        if self._rec_worker is w:
            self._rec_worker = None
        if self._run_worker is w:
            self._run_worker = None
        if w in self._live_workers:
            self._live_workers.remove(w)
        try:
            w.deleteLater()
        except Exception:
            pass

    def _sync_controls(self):
        rec_busy = bool(self._rec_busy)
        run_busy = bool(self._run_busy)
        has_user = self._user_wav is not None and np.asarray(self._user_wav).size > 0
        self.btn_rec.setEnabled(not run_busy)
        self.btn_imp_user.setEnabled((not rec_busy) and (not run_busy))
        self.chk_keep_dry.setEnabled(not rec_busy and not run_busy)
        self.btn_clear_dry.setEnabled(not rec_busy and not run_busy)
        self.btn_pick_ref.setEnabled(not run_busy)
        self.btn_clr_ref.setEnabled(not run_busy)
        self.btn_play_dry.setEnabled(has_user and (not rec_busy))
        self.btn_run.setEnabled(has_user and not rec_busy and not run_busy and not self._ref_invalid)
        self.btn_apply.setEnabled(self._result is not None and (not run_busy))

    def _toggle_record(self):
        if self._rec_busy and self._rec_worker is not None:
            self._rec_worker.request_stop()
            return
        self._stop_playback()
        host = self.studio.host_combo.currentText() if hasattr(self.studio, "host_combo") else ""
        inp = self.studio.in_combo.currentText() if hasattr(self.studio, "in_combo") else ""
        channel = None
        if host.strip().upper() == "ASIO":
            # 只在 UI 线程读取当前选择，避免录音线程接触 Qt 控件。
            try:
                values = self.studio._collect_values()
                channel = values["asio_input_channel"]
                if not inp or values["sg_output_device"] != inp or values["sg_input_device"] != inp:
                    raise ValueError("请选择同一 ASIO 驱动的输入和输出")
            except Exception as exc:
                self.lbl_rec_stat.setText("ASIO 录音设置不可用（%s）" % exc)
                return
        w = CalibRecordWorker(6.0, host, inp, parent=self, asio_input_channel=channel)
        w.level.connect(self._on_rec_level)
        w.finished_ok.connect(self._on_rec_done)
        w.failed.connect(self._on_rec_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._rec_worker = w
        self._rec_busy = True
        self.btn_rec.setText("■  点击结束录音")
        self.btn_rec.setObjectName("primaryRunning")
        self.btn_rec.style().unpolish(self.btn_rec)
        self.btn_rec.style().polish(self.btn_rec)
        self.lbl_rec_stat.setText("● 正在录音… 先安静 1 秒测底噪，再自然朗读下方句子")
        self._sync_controls()
        w.start()

    def _on_rec_level(self, rms, elapsed):
        if hasattr(self.wave_pill, "feed_rms"):
            self.wave_pill.feed_rms(rms, running=True)
        phase = "请保持安静测底噪…" if elapsed < 0.9 else "请自然朗读下方校准句…"
        self.lbl_rec_stat.setText("● %.1fs / 6.0s · %s" % (elapsed, phase))

    def _reset_rec_btn(self):
        self.btn_rec.setText("●  重新录制 6 秒")
        self.btn_rec.setObjectName("primary")
        self.btn_rec.style().unpolish(self.btn_rec)
        self.btn_rec.style().polish(self.btn_rec)
        if hasattr(self.wave_pill, "clear"):
            self.wave_pill.clear()

    def _discard_results(self):
        self._result = None
        self.res_box.hide()
        self._clear_preset_cards()
        self.prog_bar.setValue(0)
        self.btn_apply.setEnabled(False)
        if self._user_wav is not None:
            self.lbl_prog.setText("干声已就绪，可开始校准")

    def _remove_dry_copy(self):
        try:
            self._store.clear_dry()
        except OSError:
            self.lbl_rec_stat.setText("本地干声未能删除，请检查文件权限后再点「清除干声」")
            return False
        return True

    def _set_keep_checked(self, checked):
        # 仅反映本机保存状态。只有用户主动取消勾选时才删除已有副本。
        old = self.chk_keep_dry.blockSignals(True)
        self.chk_keep_dry.setChecked(checked)
        self.chk_keep_dry.blockSignals(old)

    def _save_dry_if_enabled(self):
        if not self.chk_keep_dry.isChecked() or self._user_wav is None:
            return False
        try:
            self._store.save_dry(self._user_wav, self._user_sr)
        except (OSError, RuntimeError, ValueError):
            saved = os.path.isfile(self._store.dry_path)
            self._set_keep_checked(saved)
            self.lbl_rec_stat.setText(
                "本次干声未保存，本机仍保留上次副本，可点「清除干声」删除" if saved
                else "本次干声未保存，仅在当前会话可用，请检查文件权限后重试"
            )
            return False
        return True

    def _keep_dry_changed(self, enabled):
        if enabled:
            if self._save_dry_if_enabled():
                self.lbl_rec_stat.setText("已保存本地干声，重启后可直接复用")
        elif not self._remove_dry_copy():
            self._set_keep_checked(True)
        elif self._user_wav is not None:
            self.lbl_rec_stat.setText("已删除本地干声，当前会话仍可复用")

    def _clear_dry(self):
        self._stop_playback()
        self._user_wav = None
        self._user_label = ""
        self._discard_results()
        self.lbl_prog.setText("请录制或导入干声")
        self.btn_rec.setText("●  录制 6 秒干声")
        if self._remove_dry_copy():
            self._set_keep_checked(False)
            self.lbl_rec_stat.setText("已清除干声，可重新录制或导入")
        self._sync_controls()

    def _on_rec_done(self, wav, sr):
        if getattr(self, "_closing", False):
            return
        self._rec_busy = False
        self._reset_rec_btn()
        self._stop_playback()
        self._user_wav = wav
        self._user_sr = int(sr)
        self._discard_results()
        dur = wav.size / float(max(1, sr))
        mic = cal.analyze_mic_levels(wav, sr)
        if mic["has_speech"]:
            self._user_label = (
                "✓ 已保留干声（%.1f 秒 · 底噪 %.1f dB / 说话 %.1f dB，切模型可直接复用）"
                % (dur, mic["noise_floor_db"], mic["speech_rms_db"])
            )
            self.lbl_rec_stat.setText(
                "✓ 已录制 %.1f 秒干声 · 底噪 %.1f dB / 说话 %.1f dB"
                % (dur, mic["noise_floor_db"], mic["speech_rms_db"])
            )
            self.lbl_prog.setText("干声已就绪，点击「开始声线校准」即可分析推荐参数")
        else:
            self._user_label = "⚠ 上次录音 %.1f 秒但声音偏小，建议重录" % dur
            self.lbl_rec_stat.setText("⚠ 录音 %.1f 秒但声音偏小，建议靠近麦克风重录" % dur)
        self._save_dry_if_enabled()
        self._sync_controls()

    def _on_rec_failed(self, err):
        self._rec_busy = False
        self._reset_rec_btn()
        self.lbl_rec_stat.setText("录音失败：%s" % err)
        self._sync_controls()

    def _import_user_audio(self):
        p, _ = QFileDialog.getOpenFileName(self, "导入你的干声录音", "", AUDIO_FILTER)
        if not p:
            return
        try:
            self._stop_playback()
            rvc_dir = getattr(self.studio, "_app_install_dir", lambda: "")()
            wav, sr = cal.load_audio_mono(p, target_sr=48000, rvc_dir=rvc_dir)
            self._user_wav = wav
            self._user_sr = sr
            self._discard_results()
            dur = wav.size / float(sr)
            mic = cal.analyze_mic_levels(wav, sr)
            self._user_label = "✓ 已沿用导入干声 %s（%.1f 秒）" % (os.path.basename(p), dur)
            self.lbl_rec_stat.setText(
                "✓ 已导入 %s（%.1f 秒 · 底噪 %.1f dB）"
                % (os.path.basename(p), dur, mic["noise_floor_db"])
            )
            self.lbl_prog.setText("干声已就绪，点击「开始声线校准」即可分析推荐参数")
            self._save_dry_if_enabled()
        except Exception as exc:
            self.lbl_rec_stat.setText("导入失败：%s" % exc)
        self._sync_controls()

    def _pick_ref_audio(self):
        start = os.path.dirname(self.pth_path) if self.pth_path else ""
        p, _ = QFileDialog.getOpenFileName(self, "选择模型原声参考音频", start, AUDIO_FILTER)
        if p:
            self._set_ref_path(p)

    def _set_ref_path(self, path):
        if self._run_busy:
            return
        self._stop_playback()
        self._discard_results()
        path = os.path.abspath(path) if path else ""
        self._show_reference(path)
        try:
            self._store.save_reference(path)
        except (OSError, ValueError):
            if self._ref_invalid:
                self.lbl_ref_info.setText("参考文件已失效，本机记录未更新，请重新选择或清除")
            elif path:
                self.lbl_ref_info.setText("本次使用 %s，本机记录未更新，请检查权限后重新选择" % os.path.basename(path))
            else:
                self.lbl_ref_info.setText("本次已切换到无参考模式，本机记录未删除，请检查权限后再点「清除」")
                self.btn_clr_ref.setVisible(True)
        self._sync_controls()

    def _show_reference(self, path, invalid=False):
        has_ref = bool(path and os.path.isfile(path))
        self._ref_invalid = invalid or (bool(path) and not has_ref)
        self._ref_path = path if has_ref else ""
        self.btn_play_ref.setVisible(has_ref)
        self.btn_clr_ref.setVisible(has_ref or self._ref_invalid)
        self.hint_row_w.setVisible(not has_ref and not self._ref_invalid)
        self.lbl_ref_info.setToolTip(path)
        if self._ref_invalid:
            self.lbl_ref_info.setText("参考文件已失效，请重新选择或点「清除」改用无参考模式")
        elif has_ref:
            self.lbl_ref_info.setText("✓ %s（仅保存路径，清除记录不会删除源文件）" % os.path.basename(path))
        else:
            self.lbl_ref_info.setText("拖入 3–10 秒清晰参考音频以对齐音调与声线粗细。留空则按下方目标声线自探测。")

    def _reference_ready(self):
        if self._ref_path and not os.path.isfile(self._ref_path):
            self._stop_playback()
            self._discard_results()
            self._show_reference(self._ref_path)
            self._sync_controls()
        return not self._ref_invalid

    def _start_calibration(self):
        if self._user_wav is None or self._run_busy or not self._reference_ready():
            return
        self._stop_playback()
        self.prog_bar.setValue(3)
        self.lbl_prog.setText("正在启动声学分析…")
        rvc_dir = getattr(self.studio, "_app_install_dir", lambda: "")()
        w = CalibRunWorker(
            self.studio.engine,
            self.pth_path,
            self.index_path,
            self._user_wav,
            self._user_sr,
            self._ref_path,
            self._current_target_hint(),
            rvc_dir,
            parent=self,
        )
        w.progress.connect(self._on_calib_progress)
        w.finished_ok.connect(self._on_calib_done)
        w.failed.connect(self._on_calib_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._run_worker = w
        self._run_busy = True
        self._sync_controls()
        w.start()

    def _on_calib_progress(self, pct, msg):
        self.prog_bar.setValue(max(0, min(100, int(pct))))
        self.lbl_prog.setText(msg)

    def _on_calib_failed(self, err):
        self._run_busy = False
        self.prog_bar.setValue(0)
        self.lbl_prog.setText("校准失败：%s" % err)
        self._sync_controls()

    def _on_calib_done(self, res):
        self._run_busy = False
        self._result = res
        self._render_results(res)
        self._sync_controls()

    def _render_results(self, res):
        uf = res["user_f0"]
        mic = res["mic"]
        rec = res["recommended"]
        lv, ls = self._diag_vals["user"]
        lv.setText("%.0f Hz" % uf["median"])
        ls.setText("自然音域 %.0f–%.0f Hz" % (uf["p20"], uf["p80"]))

        lv, ls = self._diag_vals["target"]
        if res["mode"] == "reference" and res.get("ref_f0"):
            lv.setText("%.0f Hz → %+d st" % (res["ref_f0"]["median"], rec["pitch"]))
            ls.setText("参考原声精准对齐 · Formant %+.2f" % (rec["formant"] / 100.0))
        else:
            lv.setText("推荐 %+d st" % rec["pitch"])
            ls.setText("无参考谐波甜区 · 可下方试听微调")

        lv, ls = self._diag_vals["mic"]
        lv.setText("底噪 %.0f dB · SNR %.0f dB" % (mic["noise_floor_db"], mic["snr_db"]))
        ls.setText("建议门限 %d dB · 增益 %d%%" % (mic["threhold"], mic["input_gain"]))

        self._clear_preset_cards()

        for pr in res["presets"]:
            pid = pr["id"]
            prm = pr["params"]
            card_w = QFrame()
            card_w.setObjectName("closeOpt")
            card_w.setCursor(Qt.PointingHandCursor)
            cl = QVBoxLayout(card_w)
            cl.setContentsMargins(13, 10, 13, 10)
            cl.setSpacing(5)

            top = QHBoxLayout()
            top.setSpacing(7)
            lt = QLabel(pr["title"])
            lt.setStyleSheet("font-size: 13px; font-weight: 700;")
            lb = QLabel(pr["badge"])
            lb.setObjectName("calibBadgeAccent" if pid == "rec" else "calibBadge")
            lsc = QLabel(pr["score_text"])
            lsc.setObjectName("sectionHint")
            b_play = QPushButton("▶  试听对比")
            b_play.setObjectName("auditionBtn")
            b_play.setCursor(Qt.PointingHandCursor)
            b_play.clicked.connect(lambda _c=False, k=pid, p=pr: self._toggle_play_preset(k, p))
            top.addWidget(lt)
            top.addWidget(lb)
            top.addWidget(lsc)
            top.addStretch(1)
            top.addWidget(b_play)
            cl.addLayout(top)

            ld = QLabel(pr["desc"])
            ld.setObjectName("hint")
            cl.addWidget(ld)

            p_txt = (
                "音调 %+d st · 粗细 %+.2f · 自然度 %d%% · 索引 %d%% · 响度 %d%% · 齿音 %d%% · EQ %d dB"
                % (
                    prm["pitch"], prm["formant"] / 100.0, prm.get("naturalness", 35),
                    prm["index_rate"], prm["rms_mix_rate"], prm["deess"], prm["eq_high"],
                )
            )
            lp = QLabel(p_txt)
            lp.setStyleSheet("font-size: 11px; font-weight: 600;")
            lp.setWordWrap(True)
            cl.addWidget(lp)

            card_w.mousePressEvent = lambda _e, k=pid: self._select_preset(k)
            self._preset_cards[pid] = card_w
            self._preset_play_btns[pid] = b_play
            self.cards_lay.addWidget(card_w)

        self.res_box.setVisible(True)
        self._select_preset("rec")
        # 展开弹窗高度让 3 格诊断 + 3 组方案一览无余（不超出可用屏幕高度）
        scr = self.screen() or (self.parentWidget().screen() if self.parentWidget() else None)
        avail_h = scr.availableGeometry().height() if scr is not None else 900
        target_h = min(790, max(580, avail_h - 56))
        self.resize(self.width(), target_h)
        self._recenter()
        QTimer.singleShot(0, lambda: self._scroll.verticalScrollBar().setValue(self._scroll.verticalScrollBar().maximum()))

    def _clear_preset_cards(self):
        while self.cards_lay.count():
            it = self.cards_lay.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
        self._preset_cards.clear()
        self._preset_play_btns.clear()

    def _select_preset(self, pid):
        self._selected_id = pid
        for k, box in self._preset_cards.items():
            box.setProperty("selected", "true" if k == pid else "false")
            box.style().unpolish(box)
            box.style().polish(box)

    def _play_clip(self, key, audio, sr):
        if self._playing_key == key:
            self._stop_playback()
            return
        self._stop_playback()
        eng = getattr(self.studio, "engine", None)
        if eng is None or not hasattr(eng, "play_audition"):
            self.lbl_prog.setText("音频引擎尚未就绪，请稍候再试听")
            return
        self._playing_key = key
        self._update_play_buttons()
        mon = self.studio._get_monitor_device() if hasattr(self.studio, "_get_monitor_device") else ""
        host = self.studio.host_combo.currentText() if hasattr(self.studio, "host_combo") else ""
        if host.strip().upper() == "ASIO":
            host = ""  # 校准回放沿用引擎的非 ASIO 监听候选，避免占用录音驱动。
        excl = self.studio.out_combo.currentText() if hasattr(self.studio, "out_combo") else ""

        def _done(err=""):
            if getattr(self, "_closing", False):
                return
            try:
                self._play_done.emit(key, err or "")
            except RuntimeError:
                pass

        ok = eng.play_audition(audio, sr, preferred_name=mon, preferred_hostapi=host, exclude_name=excl, on_done=_done)
        if not ok:
            self._playing_key = ""
            self._update_play_buttons()

    def _on_play_finished(self, key, err):
        if self._playing_key == key:
            self._playing_key = ""
            self._update_play_buttons()
        if err:
            self.lbl_prog.setText("试听提示：%s" % err)

    def _stop_playback(self):
        eng = getattr(self.studio, "engine", None)
        if eng is not None and hasattr(eng, "stop_audition_playback"):
            eng.stop_audition_playback()
        self._playing_key = ""
        self._update_play_buttons()

    def _update_play_buttons(self):
        self.btn_play_dry.setText("■ 停止" if self._playing_key == "dry" else "▶ 原声")
        self.btn_play_ref.setText("■ 停止" if self._playing_key == "ref" else "▶ 听参考")
        for pid, btn in self._preset_play_btns.items():
            playing = self._playing_key == pid
            btn.setText("■  停止试听" if playing else "▶  试听对比")
            btn.setProperty("state", "play" if playing else "idle")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _toggle_play_preset(self, pid, pr):
        self._select_preset(pid)
        self._play_clip(pid, pr["audio"], pr["sr"])

    def _play_user_dry(self):
        if self._result is not None and self._result.get("user_dry_audio") is not None:
            self._play_clip("dry", self._result["user_dry_audio"], self._result["sr"])
        elif self._user_wav is not None:
            self._play_clip("dry", self._user_wav, self._user_sr)

    def _play_ref_audio(self):
        if not self._reference_ready() or not self._ref_path:
            return
        if self._result is not None and self._result.get("ref_preview_audio") is not None:
            self._play_clip("ref", self._result["ref_preview_audio"], self._result["sr"])
            return
        try:
            rvc_dir = getattr(self.studio, "_app_install_dir", lambda: "")()
            wav, sr = cal.load_audio_mono(self._ref_path, target_sr=48000, rvc_dir=rvc_dir)
            seg = cal.select_best_speech_window(wav, sr, max_sec=5.0)
            self._play_clip("ref", seg, sr)
        except Exception as exc:
            self.lbl_prog.setText("参考音频解码失败：%s" % exc)

    def chosen_preset(self):
        if not self._result:
            return None, False
        for pr in self._result["presets"]:
            if pr["id"] == self._selected_id:
                return pr, self.chk_apply_mic.isChecked()
        return self._result["presets"][0], self.chk_apply_mic.isChecked()

    def has_running_workers(self):
        return any(w.isRunning() for w in list(_ORPHAN_CALIB_WORKERS) + list(self._live_workers))

    def _cleanup_workers(self):
        self._closing = True
        self._stop_playback()
        for w in list(self._live_workers):
            try:
                if hasattr(w, "request_stop"):
                    w.request_stop()
                if w.isRunning():
                    w.wait(4000)
                if w.isRunning():
                    # 仍未退出时先断开全部信号再脱离父对象托管，防野回调与 0xC0000409 崩溃
                    for sig_name in ("level", "progress", "finished_ok", "failed", "finished"):
                        sig = getattr(w, sig_name, None)
                        if sig is not None:
                            try:
                                sig.disconnect()
                            except Exception:
                                pass
                    w.setParent(None)
                    _ORPHAN_CALIB_WORKERS.append(w)
                    w.finished.connect(
                        lambda _w=w: (
                            _ORPHAN_CALIB_WORKERS.remove(_w) if _w in _ORPHAN_CALIB_WORKERS else None,
                            _w.deleteLater(),
                        )
                    )
            except Exception:
                pass
        self._live_workers.clear()
        self._rec_worker = None
        self._run_worker = None
        self._rec_busy = False
        self._run_busy = False

    def paintEvent(self, _event):
        # 轻量分层柔影替代整窗体 QGraphicsDropShadowEffect，避免录麦动画期间每帧全窗 CPU 模糊
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(12, 12, -12, -12)
        dark = getattr(self, "_dark_shadow", False)
        alphas = (28, 18, 11, 6, 3) if dark else (14, 9, 6, 3, 2)
        for i, a in enumerate(alphas):
            d = i * 2 + 1
            path = QPainterPath()
            path.addRoundedRect(r.adjusted(-d, -d + 2, d, d + 4), 14 + d * 0.5, 14 + d * 0.5)
            p.fillPath(path, QColor(0, 0, 0, a))
        p.end()

    def reject(self):
        self._cleanup_workers()
        super().reject()

    def accept(self):
        self._cleanup_workers()
        super().accept()

    def _recenter(self):
        par = self.parentWidget()
        if par is not None and par.isVisible():
            g = par.frameGeometry()
            x = g.center().x() - self.width() // 2
            y = max(24, g.center().y() - self.height() // 2)
            self.move(x, y)

    def showEvent(self, event):
        super().showEvent(event)
        self._recenter()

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
