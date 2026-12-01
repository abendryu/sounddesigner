"""Окно программы «Чистый голос»: перетаскивание файлов, очередь, прогресс."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QObject, QRectF, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QKeySequence,
                           QLinearGradient, QPainter, QPainterPath, QPalette, QPixmap)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMenu, QMessageBox,
                               QPushButton, QStyle, QStyledItemDelegate, QStyleOptionButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

import engine

APP_NAME = "Чистый голос"
ACCENT = QColor("#6C5CE7")
OK_COLOR = QColor("#2EAD6B")
ERR_COLOR = QColor("#E5484D")

ROLE_STATE = Qt.UserRole + 1
ROLE_PROGRESS = Qt.UserRole + 2
ROLE_STAGE = Qt.UserRole + 3

COL_FILE, COL_DUR, COL_IN, COL_OUT, COL_NR, COL_STATUS = range(6)


def num(value: float, spec: str = ".1f") -> str:
    """Число с настоящим знаком минус."""
    return format(value, spec).replace("-", "−")


def fmt_duration(sec: float | None) -> str:
    if sec is None:
        return "—"
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def make_icon_pixmap(size: int) -> QPixmap:
    """Иконка: скруглённый квадрат с градиентом и звуковой волной."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    m = size * 0.08
    rect = QRectF(m, m, size - 2 * m, size - 2 * m)
    grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
    grad.setColorAt(0, QColor("#8B7CF6"))
    grad.setColorAt(1, QColor("#4F3CC9"))
    path = QPainterPath()
    path.addRoundedRect(rect, size * 0.2, size * 0.2)
    p.fillPath(path, grad)
    heights = [0.22, 0.42, 0.62, 0.42, 0.22]
    bar_w = rect.width() * 0.085
    gap = rect.width() * 0.06
    total = len(heights) * bar_w + (len(heights) - 1) * gap
    x = rect.center().x() - total / 2
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 240))
    for h in heights:
        bh = rect.height() * h
        p.drawRoundedRect(QRectF(x, rect.center().y() - bh / 2, bar_w, bh), bar_w / 2, bar_w / 2)
        x += bar_w + gap
    p.end()
    return pm


def make_icon() -> QIcon:
    icon = QIcon()
    for s in (16, 32, 64, 128, 256, 512):
        icon.addPixmap(make_icon_pixmap(s))
    return icon


def set_mac_app_name(name: str) -> None:
    """Имя в строке меню macOS вместо «Python». Без pyobjc — через objc runtime."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

        def send(restype, *argtypes):
            return ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(addr)

        sel = objc.sel_registerName
        bundle = send(ctypes.c_void_p)(objc.objc_getClass(b"NSBundle"), sel(b"mainBundle"))
        info = send(ctypes.c_void_p)(bundle, sel(b"infoDictionary"))
        if not info:
            return
        responds = send(ctypes.c_bool, ctypes.c_void_p)(info, sel(b"respondsToSelector:"),
                                                        sel(b"setObject:forKey:"))
        if not responds:
            return
        mkstr = send(ctypes.c_void_p, ctypes.c_char_p)
        ns_string = objc.objc_getClass(b"NSString")
        value = mkstr(ns_string, sel(b"stringWithUTF8String:"), name.encode())
        key = mkstr(ns_string, sel(b"stringWithUTF8String:"), b"CFBundleName")
        send(None, ctypes.c_void_p, ctypes.c_void_p)(info, sel(b"setObject:forKey:"), value, key)
    except Exception:  # noqa: BLE001 — косметика, не мешаем запуску
        pass


def collect_files(paths: list[str]) -> tuple[list[str], int]:
    """Файлы и папки (рекурсивно) → список аудио/видео; второе значение — сколько пропущено."""
    found, skipped = [], 0
    for path in paths:
        if os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != engine.OUT_DIR_NAME)
                for name in sorted(files):
                    full = os.path.join(root, name)
                    if engine.is_audio_file(full):
                        found.append(full)
                    elif not name.startswith("."):
                        skipped += 1
        elif os.path.isfile(path):
            if engine.is_audio_file(path):
                found.append(path)
            else:
                skipped += 1
    return found, skipped


@dataclass
class Job:
    id: int
    src: str
    item: QTreeWidgetItem
    duration: float | None = None
    state: str = "wait"  # wait | queued | run | done | error
    out: str | None = None
    future: object = None
    result: dict = field(default_factory=dict)


class StatusDelegate(QStyledItemDelegate):
    """Колонка «Статус»: полоса прогресса с названием этапа или итог."""

    def paint(self, painter, option, index):
        style = option.widget.style() if option.widget else QApplication.style()
        style.drawPrimitive(QStyle.PE_PanelItemViewItem, option, painter, option.widget)
        state = index.data(ROLE_STATE) or "wait"
        stage = index.data(ROLE_STAGE) or ""
        frac = float(index.data(ROLE_PROGRESS) or 0.0)
        r = option.rect.adjusted(6, 0, -8, 0)
        selected = bool(option.state & QStyle.State_Selected)
        text_color = option.palette.color(QPalette.HighlightedText if selected else QPalette.Text)
        dim = QColor(text_color)
        dim.setAlphaF(0.55)

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        font = QFont(option.font)
        if state == "run":
            bar = QRectF(r.left(), r.center().y() + 3, r.width(), 4)
            track = QColor(text_color)
            track.setAlphaF(0.12)
            painter.setPen(Qt.NoPen)
            painter.setBrush(track)
            painter.drawRoundedRect(bar, 2, 2)
            painter.setBrush(ACCENT if not selected else QColor(text_color))
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), max(4.0, bar.width() * frac), 4), 2, 2)
            font.setPointSizeF(font.pointSizeF() * 0.9)
            painter.setFont(font)
            painter.setPen(text_color)
            label_rect = QRectF(r.left(), r.top(), r.width(), r.height() / 2 + 2)
            painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignBottom, f"{stage}…")
            painter.setPen(dim)
            painter.drawText(label_rect, Qt.AlignRight | Qt.AlignBottom, f"{int(frac * 100)}%")
        else:
            labels = {
                "wait": ("Ожидает", dim),
                "queued": ("В очереди", dim),
                "done": ("✓  Готово", OK_COLOR if not selected else text_color),
                "error": ("✕  Ошибка", ERR_COLOR if not selected else text_color),
            }
            text, color = labels.get(state, ("", dim))
            if state in ("done", "error"):
                font.setWeight(QFont.DemiBold)
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(r, Qt.AlignLeft | Qt.AlignVCenter, text)
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(170, 34)


class DropZone(QFrame):
    files_dropped = Signal(list)
    pick_files = Signal()
    pick_folder = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setProperty("hover", False)

        self.icon = QLabel()
        self.icon.setAlignment(Qt.AlignCenter)
        self.title = QLabel("Перетащите сюда записи голоса")
        self.title.setObjectName("DropTitle")
        self.title.setAlignment(Qt.AlignCenter)
        self.hint = QLabel("Один файл или сразу много · аудио и видео · можно целую папку")
        self.hint.setObjectName("DropHint")
        self.hint.setAlignment(Qt.AlignCenter)

        self.btn_files = QPushButton("Выбрать файлы…")
        self.btn_folder = QPushButton("Выбрать папку…")
        for b in (self.btn_files, self.btn_folder):
            b.setCursor(Qt.PointingHandCursor)
        self.btn_files.clicked.connect(self.pick_files)
        self.btn_folder.clicked.connect(self.pick_folder)
        self.buttons = QWidget()
        buttons = QHBoxLayout(self.buttons)
        buttons.setContentsMargins(0, 6, 0, 0)
        buttons.addStretch()
        buttons.addWidget(self.btn_files)
        buttons.addWidget(self.btn_folder)
        buttons.addStretch()

        lay = QVBoxLayout(self)
        self.lay = lay
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(8)
        lay.addStretch()
        lay.addWidget(self.icon)
        lay.addWidget(self.title)
        lay.addWidget(self.hint)
        lay.addWidget(self.buttons)
        lay.addStretch()
        self.set_compact(False)

    def set_compact(self, compact: bool) -> None:
        self.compact = compact
        self.icon.setPixmap(make_icon_pixmap(36 if compact else 72))
        self.icon.setVisible(not compact)
        self.hint.setVisible(not compact)
        self.buttons.setVisible(not compact)
        self.title.setText("＋  Добавить ещё — перетащите или нажмите" if compact
                           else "Перетащите сюда записи голоса")
        if compact:
            self.lay.setContentsMargins(16, 4, 16, 4)
            self.setFixedHeight(52)
        else:
            self.lay.setContentsMargins(24, 20, 24, 20)
            self.setMinimumHeight(260)
            self.setMaximumHeight(16777215)

    def set_hover(self, on: bool) -> None:
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.pick_files.emit()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.set_hover(True)

    def dragLeaveEvent(self, event):
        self.set_hover(False)

    def dropEvent(self, event):
        self.set_hover(False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)


class Bridge(QObject):
    probed = Signal(int, float)


class RoomEchoSwitch(QCheckBox):
    def __init__(self):
        super().__init__("Убрать эхо комнаты")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Приглушает отражения голоса от стен и повтор после слов.")
        self.setStyleSheet(f"""
            QCheckBox {{ spacing: 8px; }}
            QCheckBox::indicator {{
                width: 32px; height: 18px; border-radius: 9px; background: palette(mid);
            }}
            QCheckBox::indicator:checked {{ background: {ACCENT.name()}; }}
            QCheckBox::indicator:disabled {{ background: palette(midlight); }}
        """)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        track = self.style().subElementRect(QStyle.SE_CheckBoxIndicator, option, self)
        diameter = track.height() - 6
        x = track.right() - diameter - 2 if self.isChecked() else track.left() + 3
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(Qt.white)
        painter.drawEllipse(QRectF(x, track.top() + 3, diameter, diameter))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.resize(900, 620)
        self.setMinimumSize(680, 480)

        self.settings = QSettings("sounddesigner", "CleanVoice")
        self.jobs: list[Job] = []
        self.next_id = 1
        self.pool: ProcessPoolExecutor | None = None
        self.progress_q = None
        self.stopping = False
        self.probe_pool = ThreadPoolExecutor(max_workers=4)
        self.bridge = Bridge()
        self.bridge.probed.connect(self.on_probed)
        self.out_dir: str | None = self.settings.value("out_dir") or None
        if self.out_dir and not os.path.isdir(self.out_dir):
            self.out_dir = None

        self.flash_text = ""
        self.flash_timer = QTimer(self)
        self.flash_timer.setSingleShot(True)
        self.flash_timer.timeout.connect(self._clear_flash)

        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)

        self.build_ui()
        self.update_ui()

    # ─────────── интерфейс ───────────

    def build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(12)

        title = QLabel(APP_NAME)
        title.setObjectName("Title")
        subtitle = QLabel("Убирает фоновый шум и выводит громкость голоса в стандарт площадок — "
                          "результат сразу готов для видео.")
        subtitle.setObjectName("Subtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        self.drop = DropZone()
        self.drop.files_dropped.connect(self.add_paths)
        self.drop.pick_files.connect(self.choose_files)
        self.drop.pick_folder.connect(self.choose_folder)
        root.addWidget(self.drop, 1)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(6)
        self.tree.setHeaderLabels(["Файл", "Длительность", "Было", "Стало", "Шумодав", "Статус"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setItemDelegateForColumn(COL_STATUS, StatusDelegate(self.tree))
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        self.tree.itemDoubleClicked.connect(self.on_double_click)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(COL_FILE, QHeaderView.Stretch)
        for col in (COL_DUR, COL_IN, COL_OUT, COL_NR):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(COL_STATUS, QHeaderView.Fixed)
        header.resizeSection(COL_STATUS, 180)
        for col in (COL_DUR, COL_IN, COL_OUT, COL_NR):
            self.tree.headerItem().setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
        root.addWidget(self.tree, 3)

        # настройки
        opts = QHBoxLayout()
        opts.setSpacing(8)
        self.preset_box = QComboBox()
        for key, cfg in engine.PRESETS.items():
            self.preset_box.addItem(cfg["label"], key)
            self.preset_box.setItemData(self.preset_box.count() - 1, cfg["hint"], Qt.ToolTipRole)
        self.format_box = QComboBox()
        for key, cfg in engine.FORMATS.items():
            self.format_box.addItem(cfg["label"], key)
            self.format_box.setItemData(self.format_box.count() - 1, cfg["hint"], Qt.ToolTipRole)
        for box in (self.preset_box, self.format_box):
            box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self._restore_combo(self.preset_box, self.settings.value("preset", "video"))
        self._restore_combo(self.format_box, self.settings.value("format", "wav"))
        self.preset_box.currentIndexChanged.connect(self.save_settings)
        self.format_box.currentIndexChanged.connect(self.save_settings)
        self.preset_box.currentIndexChanged.connect(self.update_ui)
        self.format_box.currentIndexChanged.connect(self.update_ui)

        self.dest_btn = QPushButton()
        self.dest_btn.setObjectName("Link")
        self.dest_btn.setCursor(Qt.PointingHandCursor)
        self.dest_btn.clicked.connect(self.choose_destination)

        opts.addWidget(self._caption("Стандарт:"))
        opts.addWidget(self.preset_box)
        opts.addSpacing(10)
        opts.addWidget(self._caption("Формат:"))
        opts.addWidget(self.format_box)
        opts.addSpacing(10)
        opts.addWidget(self._caption("Сохранять:"))
        opts.addWidget(self.dest_btn, 1)
        root.addLayout(opts)

        self.room_echo = RoomEchoSwitch()
        self.room_echo.setChecked(self.settings.value("room_echo", False, type=bool))
        self.room_echo.toggled.connect(self.save_settings)
        root.addWidget(self.room_echo, 0, Qt.AlignLeft)

        # действия
        actions = QHBoxLayout()
        self.summary = QLabel()
        self.summary.setObjectName("Summary")
        self.clear_btn = QPushButton("Очистить список")
        self.clear_btn.clicked.connect(self.clear_list)
        self.open_btn = QPushButton("Открыть папку с результатом")
        self.open_btn.clicked.connect(self.open_results)
        self.run_btn = QPushButton("Обработать")
        self.run_btn.setObjectName("Primary")
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.setMinimumWidth(170)
        self.run_btn.clicked.connect(self.toggle_run)
        actions.addWidget(self.summary, 1)
        actions.addWidget(self.clear_btn)
        actions.addWidget(self.open_btn)
        actions.addWidget(self.run_btn)
        root.addLayout(actions)

        self.setCentralWidget(central)

        add_action = QAction("Добавить файлы…", self)
        add_action.setShortcut(QKeySequence.Open)
        add_action.triggered.connect(self.choose_files)
        remove_action = QAction("Убрать выбранные", self)
        remove_action.setShortcuts([QKeySequence.Delete, QKeySequence(Qt.Key_Backspace)])
        remove_action.triggered.connect(self.remove_selected)
        run_action = QAction("Обработать", self)
        run_action.setShortcut(QKeySequence("Ctrl+Return"))
        run_action.triggered.connect(self.toggle_run)
        for a in (add_action, remove_action, run_action):
            self.addAction(a)
        file_menu = self.menuBar().addMenu("Файл")
        file_menu.addAction(add_action)
        file_menu.addAction(run_action)
        file_menu.addSeparator()
        file_menu.addAction(remove_action)

        self.setStyleSheet(self.stylesheet())

    @staticmethod
    def _caption(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("Caption")
        return lbl

    @staticmethod
    def _restore_combo(box: QComboBox, key) -> None:
        idx = box.findData(key)
        if idx >= 0:
            box.setCurrentIndex(idx)

    def stylesheet(self) -> str:
        a = ACCENT
        return f"""
        #Title {{ font-size: 24px; font-weight: 700; }}
        #Subtitle, #DropHint, #Caption, #Summary {{ color: palette(placeholder-text); }}
        #Subtitle {{ font-size: 13px; }}
        #DropZone {{
            border: 2px dashed palette(mid);
            border-radius: 14px;
            background: transparent;
        }}
        #DropZone[hover="true"] {{
            border: 2px solid {a.name()};
            background: rgba({a.red()}, {a.green()}, {a.blue()}, 28);
        }}
        #DropTitle {{ font-size: 17px; font-weight: 600; }}
        #DropHint {{ font-size: 12px; }}
        QPushButton#Primary {{
            background: {a.name()};
            color: white;
            border: none;
            border-radius: 8px;
            padding: 8px 22px;
            font-size: 14px;
            font-weight: 600;
        }}
        QPushButton#Primary:hover {{ background: {a.lighter(112).name()}; }}
        QPushButton#Primary:pressed {{ background: {a.darker(115).name()}; }}
        QPushButton#Primary:disabled {{
            background: rgba({a.red()}, {a.green()}, {a.blue()}, 90);
            color: rgba(255, 255, 255, 170);
        }}
        QPushButton#Primary[stop="true"] {{ background: #E5484D; }}
        QPushButton#Link {{
            border: none;
            background: transparent;
            color: {a.lighter(130).name() if self._is_dark() else a.name()};
            text-align: left;
            padding: 2px 0;
        }}
        QPushButton#Link:hover {{ text-decoration: underline; }}
        QTreeWidget {{ border: 1px solid palette(mid); border-radius: 8px; }}
        """

    def flash(self, text: str, ms: int = 4000) -> None:
        self.flash_text = text
        self.flash_timer.start(ms)
        self.update_ui()

    def _clear_flash(self) -> None:
        self.flash_text = ""
        self.update_ui()

    def _is_dark(self) -> bool:
        return self.palette().color(QPalette.Window).lightness() < 128

    # ─────────── файлы ───────────

    def choose_files(self) -> None:
        if self.is_running():
            return
        exts = " ".join(f"*{e}" for e in sorted(engine.AUDIO_EXTS))
        start = self.settings.value("last_dir", os.path.expanduser("~"))
        files, _ = QFileDialog.getOpenFileNames(self, "Выберите записи голоса", start,
                                                f"Аудио и видео ({exts});;Все файлы (*)")
        if files:
            self.settings.setValue("last_dir", os.path.dirname(files[0]))
            self.add_paths(files)

    def choose_folder(self) -> None:
        if self.is_running():
            return
        start = self.settings.value("last_dir", os.path.expanduser("~"))
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с записями", start)
        if folder:
            self.settings.setValue("last_dir", folder)
            self.add_paths([folder])

    def add_paths(self, paths: list[str]) -> None:
        if self.is_running():
            self.flash("Дождитесь окончания обработки, потом добавьте файлы")
            return
        files, skipped = collect_files(paths)
        known = {os.path.realpath(j.src) for j in self.jobs}
        added = 0
        for path in files:
            real = os.path.realpath(path)
            if real in known:
                continue
            known.add(real)
            item = QTreeWidgetItem(["", "—", "", "", "", ""])
            item.setText(COL_FILE, os.path.basename(path))
            item.setToolTip(COL_FILE, path)
            for col in (COL_DUR, COL_IN, COL_OUT, COL_NR):
                item.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
            item.setData(COL_STATUS, ROLE_STATE, "wait")
            job = Job(self.next_id, path, item)
            item.setData(COL_FILE, Qt.UserRole, job.id)
            self.next_id += 1
            self.jobs.append(job)
            self.tree.addTopLevelItem(item)
            self.probe_pool.submit(self._probe, job.id, path)
            added += 1
        msg = []
        if added:
            msg.append(f"Добавлено: {added}")
        if skipped:
            msg.append(f"пропущено не аудио: {skipped}")
        if not added and not skipped and files:
            msg.append("Эти файлы уже в списке")
        if not files and not skipped:
            msg.append("Аудиофайлов не найдено")
        if msg:
            self.flash(", ".join(msg))
        else:
            self.update_ui()

    def _probe(self, job_id: int, path: str) -> None:
        dur = engine.probe_duration(path)
        self.bridge.probed.emit(job_id, dur if dur is not None else -1.0)

    def on_probed(self, job_id: int, duration: float) -> None:
        job = self.job_by_id(job_id)
        if job:
            job.duration = duration if duration >= 0 else None
            job.item.setText(COL_DUR, fmt_duration(job.duration))
            self.update_ui()

    def job_by_id(self, job_id: int) -> Job | None:
        return next((j for j in self.jobs if j.id == job_id), None)

    def selected_jobs(self) -> list[Job]:
        ids = {it.data(COL_FILE, Qt.UserRole) for it in self.tree.selectedItems()}
        return [j for j in self.jobs if j.id in ids]

    def remove_selected(self) -> None:
        if self.is_running():
            return
        for job in self.selected_jobs():
            self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(job.item))
            self.jobs.remove(job)
        self.update_ui()

    def clear_list(self) -> None:
        if self.is_running():
            return
        self.tree.clear()
        self.jobs.clear()
        self.update_ui()

    # ─────────── куда сохранять ───────────

    def choose_destination(self) -> None:
        menu = QMenu(self)
        near = menu.addAction(f"Рядом с исходниками, в папку «{engine.OUT_DIR_NAME}»")
        near.setCheckable(True)
        near.setChecked(self.out_dir is None)
        pick = menu.addAction("Выбрать папку…")
        chosen = menu.exec(self.dest_btn.mapToGlobal(self.dest_btn.rect().bottomLeft()))
        if chosen == near:
            self.out_dir = None
        elif chosen == pick:
            folder = QFileDialog.getExistingDirectory(self, "Куда сохранять результат",
                                                      self.out_dir or os.path.expanduser("~"))
            if folder:
                self.out_dir = folder
        self.save_settings()
        self.update_ui()

    def save_settings(self) -> None:
        self.settings.setValue("preset", self.preset_box.currentData())
        self.settings.setValue("format", self.format_box.currentData())
        self.settings.setValue("out_dir", self.out_dir or "")
        self.settings.setValue("room_echo", self.room_echo.isChecked())

    def output_path(self, src: str, ext: str, used: set[str]) -> str:
        folder = self.out_dir or os.path.join(os.path.dirname(src), engine.OUT_DIR_NAME)
        os.makedirs(folder, exist_ok=True)
        stem = os.path.splitext(os.path.basename(src))[0] + engine.OUT_SUFFIX
        path = os.path.join(folder, stem + ext)
        k = 2
        while path in used:
            path = os.path.join(folder, f"{stem} ({k}){ext}")
            k += 1
        used.add(path)
        return path

    # ─────────── обработка ───────────

    def is_running(self) -> bool:
        return self.pool is not None

    def toggle_run(self) -> None:
        if self.is_running():
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        todo = [j for j in self.jobs if j.state in ("wait", "error")]
        if not todo:
            todo = list(self.jobs)  # всё уже готово — обработать заново (например, в другом формате)
        if not todo:
            self.choose_files()
            return
        if not engine.find_tool("ffmpeg"):
            QMessageBox.critical(self, APP_NAME, engine.ffmpeg_install_hint())
            return
        preset = self.preset_box.currentData()
        fmt = self.format_box.currentData()
        room_echo = self.room_echo.isChecked()
        ext = engine.FORMATS[fmt]["ext"]

        long_file = any((j.duration or 0) > 20 * 60 for j in todo)
        workers = 1 if long_file else max(1, min(3, (os.cpu_count() or 2) // 3, len(todo)))
        ctx = mp.get_context("spawn")
        self.progress_q = ctx.Queue()
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                        initializer=engine.init_worker, initargs=(self.progress_q,))
        self.stopping = False
        used: set[str] = set()
        for job in todo:
            job.result = {}
            for col in (COL_IN, COL_OUT, COL_NR):
                job.item.setText(col, "")
            try:
                job.out = self.output_path(job.src, ext, used)
            except OSError as exc:
                self.finish_job(job, {"ok": False, "error": f"Нет доступа к папке для сохранения: {exc}"})
                continue
            job.state = "queued"
            job.item.setData(COL_STATUS, ROLE_STATE, "queued")
            job.item.setData(COL_STATUS, ROLE_PROGRESS, 0.0)
            job.future = self.pool.submit(engine.run_job, job.id, job.src, job.out, preset, fmt, room_echo)
        self.timer.start()
        self.update_ui()

    def stop(self) -> None:
        if not self.pool or self.stopping:
            return
        self.stopping = True
        for job in self.jobs:
            if job.state == "queued" and job.future is not None and job.future.cancel():
                job.state = "wait"
                job.item.setData(COL_STATUS, ROLE_STATE, "wait")
        self.flash("Останавливаю… текущие файлы будут дообработаны", 6000)

    def poll(self) -> None:
        if self.progress_q is not None:
            while True:
                try:
                    job_id, stage, frac = self.progress_q.get_nowait()
                except (queue.Empty, OSError, EOFError):
                    break
                job = self.job_by_id(job_id)
                if job and job.state in ("queued", "run"):
                    job.state = "run"
                    job.item.setData(COL_STATUS, ROLE_STATE, "run")
                    job.item.setData(COL_STATUS, ROLE_STAGE, stage)
                    job.item.setData(COL_STATUS, ROLE_PROGRESS, frac)

        for job in self.jobs:
            if job.state in ("queued", "run") and job.future is not None and job.future.done():
                if job.future.cancelled():
                    job.state = "wait"
                    job.item.setData(COL_STATUS, ROLE_STATE, "wait")
                    continue
                try:
                    result = job.future.result()
                except BrokenProcessPool:
                    result = {"ok": False, "error": "Процесс обработки аварийно завершился "
                                                    "(возможно, не хватило памяти)"}
                except Exception as exc:  # noqa: BLE001
                    result = {"ok": False, "error": str(exc)}
                self.finish_job(job, result)

        if not any(j.state in ("queued", "run") for j in self.jobs):
            self.finish_batch()
        else:
            self.update_ui()

    def finish_job(self, job: Job, result: dict) -> None:
        job.result = result
        job.future = None
        item = job.item
        if result.get("ok"):
            job.state = "done"
            item.setText(COL_IN, f"{num(result['in_lufs'])} LUFS")
            item.setText(COL_OUT, f"{num(result['out_lufs'])} LUFS")
            item.setText(COL_NR, f"{num(-result['nr_db'], '.0f')} дБ" if result["nr_db"] > 0 else "не нужен")
            if job.duration is None:
                job.duration = result["duration"]
                item.setText(COL_DUR, fmt_duration(job.duration))
            tip = self.report_text(job)
        else:
            job.state = "error"
            tip = result.get("error", "Неизвестная ошибка")
        item.setData(COL_STATUS, ROLE_STATE, job.state)
        for col in range(1, 6):
            item.setToolTip(col, tip)

    @staticmethod
    def report_text(job: Job) -> str:
        r = job.result
        lines = [
            f"Громкость: {num(r['in_lufs'])} → {num(r['out_lufs'])} LUFS",
            f"Пики (true peak): {num(r['in_tp'])} → {num(r['out_tp'])} dBTP",
            f"Шум в записи: {num(r['noise_db'], '.0f')} dBFS, сигнал/шум {num(r['snr_db'], '.0f')} дБ",
        ]
        if r["nr_db"] > 0:
            nr = f"Шумоподавление: {r['nr_db']:.0f} дБ"
            if r["expander_db"] > 0:
                nr += f", в паузах ещё {r['expander_db']:.0f} дБ"
            lines.append(nr)
        else:
            lines.append("Шумоподавление: не понадобилось, запись чистая")
        echo = r.get("room_echo")
        if echo is not None:
            if echo["applied"]:
                details = []
                if echo.get("echo_delay_ms") is not None:
                    details.append(f"повтор через {echo['echo_delay_ms']:.0f} мс")
                if echo.get("reverb_reduced"):
                    details.append("приглушено послезвучие")
                line = "Эхо комнаты ослаблено"
                if details:
                    line += f" ({', '.join(details)})"
                lines.append(line)
            else:
                lines.append("Анализ не подтвердил выраженного эха комнаты")
        if r.get("clicks"):
            lines.append(f"Щелчки и причмокивания: убрано {r['clicks']} "
                         f"(≈{r['clicks_per_min']:.0f} в минуту)")
        if r.get("breaths"):
            lines.append(f"Вдохи: убрано {r['breaths']} — опущены до уровня фона, "
                         f"в среднем на {r['breath_db']:.0f} дБ")
        lines.append(f"Компрессия: до {r['comp_db']:.1f} дБ на громких местах")
        if r["deess_share"] >= 0.005:
            lines.append(f"Де-эссер: смягчил шипящие на {r['deess_share'] * 100:.0f}% речи")
        if r["eq"]:
            moves = ", ".join(f"{num(g, '+.0f')} дБ {f if f < 1000 else f / 1000:g}"
                              f"{' Гц' if f < 1000 else ' кГц'}" for f, g in r["eq"])
            lines.append(f"Тембр: {moves}")
        for note in r["notes"]:
            lines.append(f"• {note[0].upper()}{note[1:]}")
        lines.append(f"Файл: {r['out_path']}")
        return "\n".join(lines)

    def finish_batch(self) -> None:
        self.timer.stop()
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
        self.pool = None
        self.progress_q = None
        done = sum(j.state == "done" for j in self.jobs)
        failed = sum(j.state == "error" for j in self.jobs)
        if (done or failed) and not self.stopping:
            if sys.platform == "darwin":
                sound = "/System/Library/Sounds/Basso.aiff" if failed else "/System/Library/Sounds/Glass.aiff"
                if os.path.exists(sound):
                    subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                QApplication.beep()
        self.stopping = False
        self.update_ui()

    # ─────────── результат ───────────

    def result_folder(self) -> str | None:
        if self.out_dir:
            return self.out_dir
        done = [j for j in self.jobs if j.state == "done" and j.out]
        return os.path.dirname(done[-1].out) if done else None

    def open_results(self) -> None:
        folder = self.result_folder()
        if folder and os.path.isdir(folder):
            self.open_local_path(folder)

    def open_local_path(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path))):
            QMessageBox.warning(self, APP_NAME, f"Не удалось открыть «{path}».")

    def reveal_result(self, path: str) -> None:
        path = os.path.abspath(path)
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
            return

        from PySide6.QtDBus import QDBusConnection, QDBusMessage, QDBusPendingCallWatcher

        bus = QDBusConnection.sessionBus()
        if not bus.isConnected():
            self.open_local_path(os.path.dirname(path))
            return
        service = "org.freedesktop.FileManager1"
        request = QDBusMessage.createMethodCall(service, "/org/freedesktop/FileManager1", service, "ShowItems")
        uri = QUrl.fromLocalFile(path).toString(QUrl.FullyEncoded)
        request.setArguments([[uri], ""])
        watcher = QDBusPendingCallWatcher(bus.asyncCall(request), self)

        def finished(call):
            if call.isError():
                self.open_local_path(os.path.dirname(path))
            call.deleteLater()

        watcher.finished.connect(finished)

    def on_double_click(self, item: QTreeWidgetItem, _col: int) -> None:
        job = self.job_by_id(item.data(COL_FILE, Qt.UserRole))
        if job and job.state == "done" and job.out and os.path.exists(job.out):
            self.reveal_result(job.out)
        elif job and job.state == "error":
            QMessageBox.warning(self, APP_NAME, f"{os.path.basename(job.src)}\n\n"
                                                f"{job.result.get('error', '')}")

    def context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if not item:
            return
        job = self.job_by_id(item.data(COL_FILE, Qt.UserRole))
        if not job:
            return
        menu = QMenu(self)
        done = job.state == "done" and job.out and os.path.exists(job.out)
        play_out = menu.addAction("Прослушать результат")
        play_out.setEnabled(bool(done))
        reveal = menu.addAction("Показать результат в Finder" if sys.platform == "darwin"
                                else "Показать результат в файловом менеджере")
        reveal.setEnabled(bool(done))
        play_src = menu.addAction("Прослушать исходник")
        menu.addSeparator()
        remove = menu.addAction("Убрать из списка")
        remove.setEnabled(not self.is_running())
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen == play_out:
            self.open_local_path(job.out)
        elif chosen == reveal:
            self.reveal_result(job.out)
        elif chosen == play_src:
            self.open_local_path(job.src)
        elif chosen == remove:
            if item not in self.tree.selectedItems():
                self.tree.clearSelection()
                item.setSelected(True)
            self.remove_selected()

    # ─────────── состояние ───────────

    def update_ui(self) -> None:
        has = bool(self.jobs)
        running = self.is_running()
        self.tree.setVisible(has)
        self.drop.set_compact(has)
        self.drop.setEnabled(not running)

        total = len(self.jobs)
        done = sum(j.state == "done" for j in self.jobs)
        failed = sum(j.state == "error" for j in self.jobs)
        if running:
            active = [j for j in self.jobs if j.state in ("queued", "run")]
            finished_now = sum(j.state in ("done", "error") for j in self.jobs)
            self.summary.setText(f"Обработка… готово {finished_now} из {finished_now + len(active)}")
        elif has:
            secs = sum(j.duration or 0 for j in self.jobs)
            parts = [f"{total} {self.plural(total, 'файл', 'файла', 'файлов')}"]
            if secs:
                parts.append(fmt_duration(secs))
            if done:
                parts.append(f"готово {done}")
            if failed:
                parts.append(f"ошибок {failed} (наведите на строку)")
            self.summary.setText(" · ".join(parts))
        else:
            self.summary.setText("")
        if self.flash_text:
            self.summary.setText(self.flash_text)

        pending = any(j.state in ("wait", "error") for j in self.jobs)
        if running:
            self.run_btn.setText("Останавливаю…" if self.stopping else "Остановить")
            self.run_btn.setProperty("stop", True)
            self.run_btn.setEnabled(not self.stopping)
        else:
            self.run_btn.setText("Обработать" if pending or not has else "Обработать заново")
            self.run_btn.setProperty("stop", False)
            self.run_btn.setEnabled(has)
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)

        self.clear_btn.setEnabled(has and not running)
        self.open_btn.setVisible(done > 0)
        self.open_btn.setEnabled(self.result_folder() is not None)
        self.preset_box.setEnabled(not running)
        self.format_box.setEnabled(not running)
        self.dest_btn.setEnabled(not running)
        self.room_echo.setEnabled(not running)
        self.dest_btn.setText(f"в папку «{engine.OUT_DIR_NAME}» рядом с файлом" if not self.out_dir
                              else self.elide_path(self.out_dir))
        self.preset_box.setToolTip(engine.PRESETS[self.preset_box.currentData()]["hint"])
        self.format_box.setToolTip(engine.FORMATS[self.format_box.currentData()]["hint"])
        self.dest_btn.setToolTip(self.out_dir or "Для каждого файла рядом с ним создаётся папка "
                                                 f"«{engine.OUT_DIR_NAME}»")
        self.tree.viewport().update()

    @staticmethod
    def plural(n: int, one: str, few: str, many: str) -> str:
        if n % 10 == 1 and n % 100 != 11:
            return one
        if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
            return few
        return many

    @staticmethod
    def elide_path(path: str) -> str:
        home = os.path.expanduser("~")
        if path.startswith(home):
            path = "~" + path[len(home):]
        return path if len(path) < 40 else "…" + path[-38:]

    # ─────────── перетаскивание на всё окно ───────────

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.is_running():
            event.acceptProposedAction()
            self.drop.set_hover(True)

    def dragLeaveEvent(self, event):
        self.drop.set_hover(False)

    def dropEvent(self, event):
        self.drop.set_hover(False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.add_paths(paths)

    def closeEvent(self, event):
        if self.is_running():
            answer = QMessageBox.question(self, APP_NAME, "Идёт обработка. Прервать и выйти?",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            processes = list(getattr(self.pool, "_processes", {}).values())
            self.pool.shutdown(wait=False, cancel_futures=True)
            for proc in processes:
                proc.terminate()
            # недописанные файлы
            for job in self.jobs:
                if job.state in ("queued", "run") and job.out and os.path.exists(job.out + ".part"):
                    try:
                        os.remove(job.out + ".part")
                    except OSError:
                        pass
        self.probe_pool.shutdown(wait=False, cancel_futures=True)
        event.accept()


class App(QApplication):
    """Принимает файлы, брошенные на иконку программы в Dock или Finder."""

    def __init__(self, argv):
        super().__init__(argv)
        self.window: MainWindow | None = None
        self.pending: list[str] = []

    def event(self, e):
        if e.type() == QEvent.FileOpen and e.file():
            self.pending.append(e.file())
            QTimer.singleShot(150, self.flush)
            return True
        return super().event(e)

    def flush(self) -> None:
        if self.window and self.pending:
            paths, self.pending = self.pending, []
            self.window.add_paths(paths)
            if sys.platform == "darwin":
                self.window.raise_()
                self.window.activateWindow()


def main() -> int:
    set_mac_app_name(APP_NAME)
    app = App(sys.argv)
    if sys.platform.startswith("linux"):
        app.setApplicationName("sounddesigner")
        app.setDesktopFileName("sounddesigner")
    else:
        app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setWindowIcon(make_icon())
    win = MainWindow()
    app.window = win
    win.show()
    app.pending += [os.path.abspath(a) for a in app.arguments()[1:] if os.path.exists(a)]
    app.flush()
    return app.exec()
