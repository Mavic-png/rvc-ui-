# -*- coding: utf-8 -*-
"""RVC Studio 离线高音质变声工作室：支持单文件/批量拖入音频，全链路 FP32 分块渲染 WAV 并内置 AB 试听。"""
import os
import re
import subprocess
import threading
import time

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from tools import calibrator as cal

AUDIO_FILTER = "音频/视频文件 (*.wav *.flac *.mp3 *.ogg *.m4a *.aac *.wma *.mp4 *.mkv *.webm);;全部文件 (*.*)"


def _safe_stem(name):
    s = re.sub(r'[\\/:*?"<>|]+', "_", (name or "").strip())
    return s or "rvc"


class _AudioDropFrame(QFrame):
    files_dropped = Signal(list)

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
            if any(u.isLocalFile() and os.path.isfile(u.toLocalFile()) for u in md.urls()):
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
            paths = [u.toLocalFile() for u in md.urls() if u.isLocalFile() and os.path.isfile(u.toLocalFile())]
            if paths:
                self.files_dropped.emit(paths)
                event.acceptProposedAction()
                return
        event.ignore()


_ORPHAN_OFFLINE_WORKERS = []


class OfflineConvertWorker(QThread):
    progress = Signal(int, str)
    file_done = Signal(int, str, object, object, int)  # idx, out_path, in_preview, out_preview, sr
    finished_all = Signal(list, float)
    failed = Signal(str)

    def __init__(self, engine, pth_path, index_path, model_tag, files, out_dir,
                 params, subtype, rvc_dir, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.pth_path = pth_path
        self.index_path = index_path
        self.model_tag = _safe_stem(model_tag)
        self.files = list(files)
        self.out_dir = (out_dir or "").strip()
        self.params = dict(params)
        self.subtype = subtype
        self.rvc_dir = rvc_dir
        self._cancel_ev = threading.Event()

    def request_cancel(self):
        self._cancel_ev.set()

    def _ensure_rvc(self):
        from configs.config import Config
        from tools.fast_rtrvc import FastRVC

        eng = self.engine
        cfg = getattr(eng, "rvc_config", None) or getattr(eng, "config", None) if eng is not None else None
        if cfg is None:
            cfg = Config()
        cur_rvc = getattr(eng, "rvc", None) if eng is not None else None
        pth_norm = os.path.normcase(os.path.abspath(self.pth_path))
        idx_norm = os.path.normcase(os.path.abspath(self.index_path)) if self.index_path else ""
        need_idx = bool(idx_norm and os.path.isfile(self.index_path) and float(self.params.get("index_rate", 0)) > 0)
        if not need_idx:
            # 显式禁用了索引时将有效 index_rate 归零，防止复用主引擎 cur_rvc 时悄悄套用残留的旧 FAISS 索引
            self.params["index_rate"] = 0
        if cur_rvc is not None and getattr(cur_rvc, "pth_path", ""):
            same_dev = str(getattr(cur_rvc, "device", "")) == str(getattr(cfg, "device", ""))
            same_pth = os.path.normcase(os.path.abspath(cur_rvc.pth_path)) == pth_norm
            cur_idx = getattr(cur_rvc, "_index_bundle", None)
            cur_idx_p = os.path.normcase(os.path.abspath(cur_idx.path)) if (cur_idx and cur_idx.path) else ""
            if same_dev and same_pth and ((not need_idx) or cur_idx_p == idx_norm):
                return cur_rvc, False
        self.progress.emit(3, "正在加载模型与索引…")
        if eng is not None and hasattr(eng, "_activate_cuda_device"):
            eng._activate_cuda_device(cfg.device)
        rate = float(self.params.get("index_rate", 0)) / 100.0 if need_idx else 0.0
        rvc = FastRVC(0, 0.0, self.pth_path, self.index_path if need_idx else "", rate, cfg, last_rvc=cur_rvc)
        return rvc, True

    def run(self):
        t0 = time.perf_counter()
        rvc = None
        loaded_new = False
        try:
            rvc, loaded_new = self._ensure_rvc()
            outputs = []
            used_out_paths = set()
            n_files = max(1, len(self.files))
            for i, src in enumerate(self.files):
                if self._cancel_ev.is_set():
                    raise RuntimeError("已取消转换")
                base = os.path.basename(src)
                stem = os.path.splitext(base)[0]
                prefix = ("[%d/%d] %s · " % (i + 1, n_files, base)) if n_files > 1 else ""
                self.progress.emit(int(i * 100 / n_files), prefix + "解码音频中…")
                in_wav, in_sr = cal.load_audio_mono(src, target_sr=48000, rvc_dir=self.rvc_dir)
                if self._cancel_ev.is_set():
                    raise RuntimeError("已取消转换")

                def _cb(p, msg, fi=i, pre=prefix):
                    overall = int((fi * 100 + p) / n_files)
                    self.progress.emit(min(99, overall), pre + msg)

                out_wav, tgt_sr = cal.convert_audio_offline(
                    rvc, in_wav, in_sr, self.params,
                    rvc_dir=self.rvc_dir, progress_cb=_cb, cancel_event=self._cancel_ev,
                )
                if self._cancel_ev.is_set():
                    raise RuntimeError("已取消转换")
                target_dir = self.out_dir if (self.out_dir and os.path.isdir(self.out_dir)) else os.path.dirname(src)
                os.makedirs(target_dir, exist_ok=True)
                out_path = os.path.join(target_dir, "%s_%s.wav" % (stem, self.model_tag))
                out_key = os.path.normcase(os.path.abspath(out_path))
                if out_key in used_out_paths:
                    seq = 2
                    while True:
                        cand = os.path.join(target_dir, "%s_%s_%d.wav" % (stem, self.model_tag, seq))
                        ckey = os.path.normcase(os.path.abspath(cand))
                        if ckey not in used_out_paths:
                            out_path = cand
                            out_key = ckey
                            break
                        seq += 1
                used_out_paths.add(out_key)
                sf.write(out_path, out_wav, int(tgt_sr), subtype=self.subtype)
                outputs.append(out_path)
                # 保留最多 25 秒的轻量试听切片用于即时 AB 对比
                max_s = int(tgt_sr * 25)
                in_prev = cal._resample_np(in_wav, in_sr, tgt_sr)[:max_s]
                out_prev = out_wav[:max_s]
                self.file_done.emit(i, out_path, in_prev, out_prev, int(tgt_sr))
            if self._cancel_ev.is_set():
                raise RuntimeError("已取消转换")
            self.progress.emit(100, "全部转换完成（共 %d 个文件，耗时 %.1f 秒）" % (len(outputs), time.perf_counter() - t0))
            self.finished_all.emit(outputs, time.perf_counter() - t0)
        except Exception as exc:
            self.failed.emit("%s: %s" % (type(exc).__name__, exc))
        finally:
            if loaded_new and rvc is not None:
                try:
                    from rvc_engine import VoiceEngine
                    from tools.cuda_graph import empty_cuda_cache_safely

                    cur_rvc = getattr(self.engine, "rvc", None) if self.engine is not None else None
                    VoiceEngine._release_old_rvc(rvc, cur_rvc)
                    empty_cuda_cache_safely(getattr(rvc, "device", None))
                except Exception:
                    pass


class OfflineDialog(QDialog):
    """离线高音质变声工作室弹窗：拖入音频 -> 一键全链路 FP32 渲染 WAV -> 内置原声/成品 AB 试听。"""

    _play_done = Signal(str, str)

    def __init__(self, studio, pth_path, index_path, model_display, params, dark=False):
        super().__init__(studio)
        self._play_done.connect(self._on_play_finished)
        self.studio = studio
        self.pth_path = pth_path
        self.index_path = index_path
        self.model_display = model_display
        self.params = dict(params)
        self._files = []
        self._outputs = {}
        self._previews = {}
        self._out_dir = ""
        self._worker = None
        self._busy = False
        self._live_workers = []
        self._playing_key = ""
        self._drag_pos = None

        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setModal(True)
        self.setObjectName("winRoot")
        self.setFixedWidth(640)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        self._dark_shadow = bool(dark)
        shell = QFrame()
        shell.setObjectName("trayShell")
        lay = QVBoxLayout(shell)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(11)
        outer.addWidget(shell)

        # ---- 顶栏 ----
        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("♫  离线高音质变声")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        pill = QLabel(model_display or os.path.basename(pth_path))
        pill.setObjectName("statusPill")
        pill.setProperty("state", "standby")
        b_cls = QPushButton("×")
        b_cls.setObjectName("winClose")
        b_cls.setFixedSize(26, 24)
        b_cls.setCursor(Qt.PointingHandCursor)
        b_cls.clicked.connect(self.reject)
        head.addWidget(title)
        head.addWidget(pill)
        head.addStretch(1)
        head.addWidget(b_cls)
        lay.addLayout(head)

        # 当前生效参数速览
        p_banner = QFrame()
        p_banner.setObjectName("subTile")
        pl = QHBoxLayout(p_banner)
        pl.setContentsMargins(12, 7, 12, 7)
        idx_on = bool(index_path and os.path.isfile(index_path) and int(self.params.get("index_rate", 0)) > 0)
        p_txt = (
            "沿用主控台参数：音调 %+d st · 粗细 %+.2f · 自然度 %d%% · 索引 %s · 响度 %d%% · 齿音 %d%% · EQ %d dB"
            % (
                int(self.params.get("pitch", 0)),
                int(self.params.get("formant", 0)) / 100.0,
                int(self.params.get("naturalness", 35)),
                ("%d%%" % int(self.params.get("index_rate", 0))) if idx_on else "关闭",
                int(self.params.get("rms_mix_rate", 30)),
                int(self.params.get("deess", 25)),
                int(self.params.get("eq_high", 0)),
            )
        )
        lp = QLabel(p_txt)
        lp.setObjectName("sectionHint")
        lp.setWordWrap(True)
        pl.addWidget(lp)
        lay.addWidget(p_banner)

        # ---- 拖放文件区 ----
        drop = _AudioDropFrame(self)
        self._drop_frame = drop
        drop.files_dropped.connect(self._add_files)
        dl = QVBoxLayout(drop)
        dl.setContentsMargins(13, 10, 13, 10)
        dl.setSpacing(7)

        dtop = QHBoxLayout()
        dtop.setSpacing(7)
        lt = QLabel("待转换音频（支持拖入单文件或批量多个 WAV/MP3/FLAC/M4A/MP4）")
        lt.setStyleSheet("font-size: 12px; font-weight: 700;")
        self.b_add = QPushButton("+ 添加音频")
        self.b_add.setObjectName("ghost")
        self.b_add.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        self.b_add.setCursor(Qt.PointingHandCursor)
        self.b_add.clicked.connect(self._pick_files)
        self.b_clr = QPushButton("清空")
        self.b_clr.setObjectName("ghost")
        self.b_clr.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        self.b_clr.setCursor(Qt.PointingHandCursor)
        self.b_clr.clicked.connect(self._clear_files)
        dtop.addWidget(lt, 1)
        dtop.addWidget(self.b_add)
        dtop.addWidget(self.b_clr)
        dl.addLayout(dtop)

        self.list_w = QListWidget()
        self.list_w.setObjectName("dirList")
        self.list_w.setMinimumHeight(110)
        self.list_w.setMaximumHeight(175)
        self.list_w.currentRowChanged.connect(lambda _r: self._sync_controls())
        dl.addWidget(self.list_w)
        lay.addWidget(drop)

        # ---- 输出设置 ----
        opt = QHBoxLayout()
        opt.setSpacing(10)
        self.chk_nr = QCheckBox("输入 AI 降噪 (GTCRN)")
        self.chk_nr.setChecked(bool(self.params.get("input_nr", False)))
        self.chk_nr.setStyleSheet("font-size: 11.5px;")
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItem("WAV 16-bit（通用）", "PCM_16")
        self.fmt_combo.addItem("WAV 32-bit 浮点（无损后期）", "FLOAT")
        self.lbl_out = QLabel("输出：原文件同目录")
        self.lbl_out.setObjectName("hint")
        self.b_dir = QPushButton("输出目录")
        self.b_dir.setObjectName("ghost")
        self.b_dir.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        self.b_dir.setCursor(Qt.PointingHandCursor)
        self.b_dir.clicked.connect(self._pick_out_dir)
        opt.addWidget(self.chk_nr)
        opt.addWidget(self.fmt_combo)
        opt.addStretch(1)
        opt.addWidget(self.lbl_out)
        opt.addWidget(self.b_dir)
        lay.addLayout(opt)

        # ---- 进度与操作 ----
        self.lbl_prog = QLabel("拖入干声或清唱音频后点击「开始转换」，长音频自动分块平滑拼接")
        self.lbl_prog.setObjectName("sectionHint")
        self.prog_bar = QProgressBar()
        self.prog_bar.setObjectName("calibProgress")
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setFixedHeight(6)
        lay.addWidget(self.lbl_prog)
        lay.addWidget(self.prog_bar)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.b_play_in = QPushButton("▶ 原声")
        self.b_play_in.setObjectName("ghost")
        self.b_play_in.setCursor(Qt.PointingHandCursor)
        self.b_play_in.clicked.connect(lambda: self._toggle_preview("in"))
        self.b_play_out = QPushButton("▶ 试听成品")
        self.b_play_out.setObjectName("auditionBtn")
        self.b_play_out.setCursor(Qt.PointingHandCursor)
        self.b_play_out.clicked.connect(lambda: self._toggle_preview("out"))
        self.b_open = QPushButton("打开位置")
        self.b_open.setObjectName("ghost")
        self.b_open.setCursor(Qt.PointingHandCursor)
        self.b_open.clicked.connect(self._open_selected_output)
        self.b_run = QPushButton("♫  开始离线变声")
        self.b_run.setObjectName("primary")
        self.b_run.setStyleSheet("padding: 7px 18px; border-radius: 9px; font-size: 12px;")
        self.b_run.setCursor(Qt.PointingHandCursor)
        self.b_run.clicked.connect(self._toggle_convert)
        foot.addWidget(self.b_play_in)
        foot.addWidget(self.b_play_out)
        foot.addWidget(self.b_open)
        foot.addStretch(1)
        foot.addWidget(self.b_run)
        lay.addLayout(foot)

        self._sync_controls()
        self.adjustSize()


    def _reap_worker(self, w):
        if w is None:
            return
        try:
            w.wait(500)
        except Exception:
            pass
        if self._worker is w:
            self._worker = None
        if w in self._live_workers:
            self._live_workers.remove(w)
        try:
            w.deleteLater()
        except Exception:
            pass

    def _sync_controls(self):
        busy = bool(self._busy)
        has_files = len(self._files) > 0
        row = self.list_w.currentRow()
        has_out = row in self._outputs and os.path.isfile(self._outputs[row])
        has_prev = row in self._previews
        self.b_add.setEnabled(not busy)
        self.b_dir.setEnabled(not busy)
        self._drop_frame.setAcceptDrops(not busy)
        self.b_clr.setEnabled(has_files and (not busy))
        self.chk_nr.setEnabled(not busy)
        self.fmt_combo.setEnabled(not busy)
        self.b_run.setEnabled(has_files)
        self.b_play_in.setEnabled(has_prev and (not busy))
        self.b_play_out.setEnabled(has_prev and (not busy))
        self.b_open.setEnabled(has_out)

    def _pick_files(self):
        if self._busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "选择待转换音频", "", AUDIO_FILTER)
        if paths:
            self._add_files(paths)

    def _add_files(self, paths):
        if self._busy:
            return
        seen = {os.path.normcase(os.path.abspath(p)) for p in self._files}
        added = 0
        for p in paths:
            if not p or not os.path.isfile(p):
                continue
            norm = os.path.normpath(os.path.abspath(p))
            k = os.path.normcase(norm)
            if k in seen:
                continue
            seen.add(k)
            self._files.append(norm)
            it = QListWidgetItem("○  %s" % os.path.basename(norm))
            it.setToolTip(norm)
            self.list_w.addItem(it)
            added += 1
        if added and self.list_w.currentRow() < 0:
            self.list_w.setCurrentRow(0)
        self._sync_controls()

    def _clear_files(self):
        self._stop_playback()
        self._files.clear()
        self._outputs.clear()
        self._previews.clear()
        self.list_w.clear()
        self.prog_bar.setValue(0)
        self.lbl_prog.setText("拖入干声或清唱音频后点击「开始转换」，长音频自动分块平滑拼接")
        self._sync_controls()

    def _pick_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出文件夹", self._out_dir or "")
        if d:
            self._out_dir = os.path.normpath(d)
            base = os.path.basename(self._out_dir) or self._out_dir
            self.lbl_out.setText("输出：%s" % base)
            self.lbl_out.setToolTip(self._out_dir)

    def _toggle_convert(self):
        if self._busy and self._worker is not None:
            self._worker.request_cancel()
            self.lbl_prog.setText("正在取消…")
            return
        if not self._files:
            return
        self._stop_playback()
        self._outputs.clear()
        self._previews.clear()
        for i in range(self.list_w.count()):
            self.list_w.item(i).setText("○  %s" % os.path.basename(self._files[i]))
        params = dict(self.params)
        params["input_nr"] = self.chk_nr.isChecked()
        subtype = str(self.fmt_combo.currentData() or "PCM_16")
        rvc_dir = getattr(self.studio, "_app_install_dir", lambda: "")()
        w = OfflineConvertWorker(
            self.studio.engine, self.pth_path, self.index_path, self.model_display,
            self._files, self._out_dir, params, subtype, rvc_dir, parent=self,
        )
        w.progress.connect(self._on_progress)
        w.file_done.connect(self._on_file_done)
        w.finished_all.connect(self._on_finished_all)
        w.failed.connect(self._on_failed)
        w.finished.connect(lambda w=w: self._reap_worker(w))
        self._live_workers.append(w)
        self._worker = w
        self._busy = True
        self.b_run.setText("■  取消转换")
        self.b_run.setObjectName("primaryRunning")
        self.b_run.style().unpolish(self.b_run)
        self.b_run.style().polish(self.b_run)
        self.prog_bar.setValue(2)
        self._sync_controls()
        w.start()

    def _on_progress(self, pct, msg):
        self.prog_bar.setValue(max(0, min(100, int(pct))))
        self.lbl_prog.setText(msg)

    def _on_file_done(self, idx, out_path, in_prev, out_prev, sr):
        self._outputs[idx] = out_path
        self._previews[idx] = (in_prev, out_prev, int(sr))
        if 0 <= idx < self.list_w.count():
            it = self.list_w.item(idx)
            it.setText("✓  %s  →  %s" % (os.path.basename(self._files[idx]), os.path.basename(out_path)))
            it.setToolTip("输出：%s" % out_path)
        self._sync_controls()

    def _reset_run_btn(self):
        self.b_run.setText("♫  开始离线变声")
        self.b_run.setObjectName("primary")
        self.b_run.style().unpolish(self.b_run)
        self.b_run.style().polish(self.b_run)

    def _on_finished_all(self, outputs, elapsed):
        self._busy = False
        self._reset_run_btn()
        if outputs and self.list_w.currentRow() < 0:
            self.list_w.setCurrentRow(0)
        self._sync_controls()
        if hasattr(self.studio, "append_log"):
            self.studio.append_log("离线高音质变声完成：共 %d 个文件（耗时 %.1f 秒）" % (len(outputs), elapsed))

    def _on_failed(self, err):
        self._busy = False
        self._reset_run_btn()
        self.lbl_prog.setText("转换中止：%s" % err)
        self._sync_controls()

    def _toggle_preview(self, kind):
        row = self.list_w.currentRow()
        if row not in self._previews:
            return
        key = "%s_%d" % (kind, row)
        if self._playing_key == key:
            self._stop_playback()
            return
        self._stop_playback()
        eng = getattr(self.studio, "engine", None)
        if eng is None or not hasattr(eng, "play_audition"):
            self.lbl_prog.setText("音频引擎未就绪，请稍候试听")
            return
        in_p, out_p, sr = self._previews[row]
        arr = in_p if kind == "in" else out_p
        self._playing_key = key
        self._update_play_btns()
        mon = self.studio._get_monitor_device() if hasattr(self.studio, "_get_monitor_device") else ""
        host = self.studio.host_combo.currentText() if hasattr(self.studio, "host_combo") else ""
        excl = self.studio.out_combo.currentText() if hasattr(self.studio, "out_combo") else ""
        def _done(err=""):
            if getattr(self, "_closing", False):
                return
            try:
                self._play_done.emit(key, err or "")
            except RuntimeError:
                pass

        ok = eng.play_audition(
            arr, sr, preferred_name=mon, preferred_hostapi=host, exclude_name=excl,
            on_done=_done,
        )
        if not ok:
            self._playing_key = ""
            self._update_play_btns()

    def _on_play_finished(self, key, err):
        if self._playing_key == key:
            self._playing_key = ""
            self._update_play_btns()
        if err:
            self.lbl_prog.setText("试听提示：%s" % err)

    def _stop_playback(self):
        eng = getattr(self.studio, "engine", None)
        if eng is not None and hasattr(eng, "stop_audition_playback"):
            eng.stop_audition_playback()
        self._playing_key = ""
        self._update_play_btns()

    def _update_play_btns(self):
        self.b_play_in.setText("■ 停止" if self._playing_key.startswith("in_") else "▶ 原声")
        playing_out = self._playing_key.startswith("out_")
        self.b_play_out.setText("■ 停止试听" if playing_out else "▶ 试听成品")
        self.b_play_out.setProperty("state", "play" if playing_out else "idle")
        self.b_play_out.style().unpolish(self.b_play_out)
        self.b_play_out.style().polish(self.b_play_out)

    def _open_selected_output(self):
        row = self.list_w.currentRow()
        out_p = self._outputs.get(row)
        if not out_p or not os.path.exists(out_p):
            return
        try:
            subprocess.Popen(["explorer", "/select," + os.path.normpath(out_p)])
        except OSError:
            try:
                os.startfile(os.path.dirname(out_p))
            except OSError:
                pass

    def has_running_workers(self):
        return any(w.isRunning() for w in list(_ORPHAN_OFFLINE_WORKERS) + list(self._live_workers))

    def _cleanup(self):
        self._closing = True
        self._stop_playback()
        for w in list(self._live_workers):
            try:
                if hasattr(w, "request_cancel"):
                    w.request_cancel()
                if w.isRunning():
                    w.wait(4000)
                if w.isRunning():
                    for sig_name in ("progress", "file_done", "all_done", "failed", "finished"):
                        sig = getattr(w, sig_name, None)
                        if sig is not None:
                            try:
                                sig.disconnect()
                            except Exception:
                                pass
                    w.setParent(None)
                    _ORPHAN_OFFLINE_WORKERS.append(w)
                    w.finished.connect(
                        lambda _w=w: (
                            _ORPHAN_OFFLINE_WORKERS.remove(_w) if _w in _ORPHAN_OFFLINE_WORKERS else None,
                            _w.deleteLater(),
                        )
                    )
            except Exception:
                pass
        self._live_workers.clear()
        self._worker = None
        self._busy = False

    def paintEvent(self, _event):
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
        self._cleanup()
        super().reject()

    def accept(self):
        self._cleanup()
        super().accept()

    def showEvent(self, event):
        super().showEvent(event)
        par = self.parentWidget()
        if par is not None and par.isVisible():
            g = par.frameGeometry()
            self.move(g.center().x() - self.width() // 2, max(24, g.center().y() - self.height() // 2))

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
