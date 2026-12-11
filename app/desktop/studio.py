"""Ilaria RVC Desktop — Native PySide6 Workspace with Sidebar Navigation."""
from __future__ import annotations

import argparse
import ctypes
import gc
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import webbrowser

DESKTOP_ROOT = Path(__file__).resolve().parent
APP_ROOT = DESKTOP_ROOT.parent
LOGS_DIR = DESKTOP_ROOT / "logs"

_QT_DEPS = DESKTOP_ROOT / "dependencies" / "qt"
if _QT_DEPS.is_dir() and str(_QT_DEPS) not in sys.path:
    sys.path.insert(0, str(_QT_DEPS))
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))


class _SafeLogTee:
    """Thread-safe stdout/stderr tee that never crashes when pythonw.exe sets streams to None."""

    def __init__(self, log_file: Path, orig_stream, level_tone: str = "info"):
        self._orig = orig_stream
        self._tone = level_tone
        self._lock = threading.Lock()
        self._log_path = log_file
        self._callbacks = []

    def add_callback(self, cb) -> None:
        with self._lock:
            self._callbacks.append(cb)

    def clear_callbacks(self) -> None:
        with self._lock:
            self._callbacks.clear()

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            if self._orig is not None:
                try:
                    self._orig.write(data)
                except Exception:
                    pass
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8", errors="replace") as fh:
                    fh.write(data)
            except Exception:
                pass
            for cb in list(self._callbacks):
                try:
                    cb(data, self._tone)
                except Exception:
                    pass
        return len(data)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return False


class _RepeatedWeightNormWarning(logging.Filter):
    """Show the legacy checkpoint warning once per desktop session."""

    def __init__(self):
        super().__init__()
        self._seen = False
        self._lock = threading.Lock()

    def filter(self, record):
        if record.name != "py.warnings" or (
            "FutureWarning: `torch.nn.utils.weight_norm` is deprecated" not in record.getMessage()
        ):
            return True
        with self._lock:
            if self._seen:
                return False
            self._seen = True
            return True


def _setup_logging() -> tuple[_SafeLogTee, _SafeLogTee]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "studio.log"
    out_tee = _SafeLogTee(log_path, sys.stdout, "info")
    err_tee = _SafeLogTee(log_path, sys.stderr, "warning")
    sys.stdout = out_tee
    sys.stderr = err_tee

    handler = logging.StreamHandler(out_tee)
    handler.addFilter(_RepeatedWeightNormWarning())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[handler],
        force=True,
    )
    logging.captureWarnings(True)
    return out_tee, err_tee


from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCursor, QIcon, QKeySequence, QPainter, QPainterPath, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from pages.page_advanced import AdvancedStuffPage
from pages.page_analyzer import AnalyzerPage
from pages.page_dashboard import DashboardPage
from pages.page_inference import InferencePage
from pages.page_models import ModelsPage
from pages.page_system import SystemPage
from pages.page_training import TrainingPage
from pages.page_tts import TTSPage
from rvc_backend import RVCBackend
from theme import (
    ASSETS_DIR,
    SelectionAccent,
    install_no_wheel_guard,
    load_stylesheet,
    make_badge,
    make_button,
    make_label,
    motion_enabled,
    set_badge,
    studio_icon,
)
from workers import BackendInitWorker

_DETACHED_THREADS: list[QThread] = []

_ILARIA_LINKS: tuple[tuple[str, str, str], ...] = (
    ("Ilaria's Ko-Fi Shop", "https://ko-fi.com/ilariaowo", "Support Ilaria on Ko-Fi"),
    ("Ilaria's RVC Website", "https://ilariarvc.shop/", "Open ilariarvc.shop"),
    ("Ilaria's Docs", "https://docs.ilariarvc.shop/", "Open Ilaria RVC Documentation"),
)

_NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("training", "Training"),
    ("mic", "Inference"),
    ("speech", "Text-to-Speech"),
    ("models", "Models"),
    ("advanced", "Advanced Stuff"),
    ("system", "System & Updates"),
)


def _rounded_icon_pixmap(path: Path, size: int = 48) -> QPixmap:
    pix = QPixmap(str(path))
    if pix.isNull():
        return QPixmap()
    scaled = pix.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    out = QPixmap(size, size)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    clip = QPainterPath()
    clip.addRoundedRect(0, 0, size, size, 12, 12)
    painter.setClipPath(clip)
    painter.drawPixmap(0, 0, scaled)
    painter.end()
    return out


class _LogBridge(QObject):
    """Marshals background thread log lines safely onto the Qt UI thread."""

    log_line = Signal(str, str)


class Studio(QMainWindow):
    def __init__(
        self,
        *,
        smoke_test: bool = False,
        screenshot_path: str = "",
        screenshot_models_path: str = "",
        screenshot_tts_path: str = "",
        init_backend: bool = True,
    ):
        super().__init__()
        install_no_wheel_guard()
        self.setWindowTitle("Ilaria RVC")
        self._fullscreen_shortcut = QShortcut(QKeySequence(Qt.Key.Key_F11), self)
        self._fullscreen_shortcut.setAutoRepeat(False)
        self._fullscreen_shortcut.activated.connect(self._toggle_fullscreen)
        ico = ASSETS_DIR / "icon.ico"
        png = ASSETS_DIR / "icon.png"
        if ico.is_file():
            self.setWindowIcon(QIcon(str(ico)))
        elif png.is_file():
            self.setWindowIcon(QIcon(str(png)))

        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        available = screen.availableGeometry()
        compact = available.height() < 860
        self.setProperty("compact", compact)
        self.setMinimumSize(min(1060, available.width() - 24), min(640, available.height() - 48))

        self.settings = QSettings("IlariaAI", "IlariaRVC")
        try:
            raw_vol = int(self.settings.value("preview_volume", 80))
        except (TypeError, ValueError):
            raw_vol = 80
        self._volume = max(0, min(100, raw_vol))
        self._smoke_test = smoke_test
        self._screenshot_path = screenshot_path
        self._screenshot_models_path = screenshot_models_path
        self._screenshot_tts_path = screenshot_tts_path
        self._requested_exit_code = 0
        self._force_closing = False

        self.backend = RVCBackend()
        self._init_worker: BackendInitWorker | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        v_pad = 10 if compact else 16
        root.setContentsMargins(16, v_pad, 16, v_pad)
        root.setSpacing(11 if compact else 16)

        # --- Header ---
        header = QHBoxLayout()
        header.setSpacing(10)
        if png.is_file():
            logo = QLabel()
            logo_sz = 40 if compact else 48
            logo.setFixedSize(logo_sz, logo_sz)
            logo.setPixmap(_rounded_icon_pixmap(png, logo_sz))
            header.addWidget(logo, alignment=Qt.AlignmentFlag.AlignVCenter)

        header.addWidget(make_label("Ilaria RVC", "compactTitle" if compact else "title"))
        self.backend.ensure_paths()
        from ilaria_updater import read_local_version
        try:
            self._display_version = read_local_version(APP_ROOT)
        except (OSError, ValueError):
            self._display_version = None
        self.badge_version = make_badge(
            f"v{self._display_version}" if self._display_version else "Version unavailable", "badge"
        )
        header.addWidget(self.badge_version, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addSpacing(6)
        separator = QFrame()
        separator.setObjectName("headerDivider")
        separator.setFixedSize(1, 23)
        header.addWidget(separator)
        header.addSpacing(6)
        self.page_heading = make_label("", "pageTitle")
        header.addWidget(self.page_heading)
        header.addStretch()

        links_row = QHBoxLayout()
        links_row.setSpacing(8)
        self.header_link_buttons: list[QPushButton] = []
        for label, url, tip in _ILARIA_LINKS:
            btn = make_button(
                label,
                lambda _=False, u=url: webbrowser.open(u),
                "headerLinkBtn",
                tooltip=tip,
            )
            btn.setIcon(studio_icon("heart", 14, "#f7a4cd"))
            btn.setIconSize(QSize(14, 14))
            links_row.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)
            self.header_link_buttons.append(btn)
        header.addLayout(links_row)
        root.addLayout(header)

        # --- Body: Left Sidebar + Right Page Stack ---
        body = QHBoxLayout()
        body.setSpacing(14 if compact else 18)
        root.addLayout(body, 1)

        sidebar_card = QFrame()
        sidebar_card.setObjectName("sidebarCard")
        sidebar_card.setFixedWidth(212 if compact else 226)
        sb_lay = QVBoxLayout(sidebar_card)
        sb_lay.setContentsMargins(10, 14, 10, 10)
        sb_lay.setSpacing(10)

        sb_lay.addWidget(make_label("WORKSPACE", "sidebarTitle"))
        self.side_nav = QListWidget()
        self.side_nav.setObjectName("sideNav")
        self.side_nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.side_nav.setIconSize(QSize(18, 18))
        self.side_nav.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.side_nav.setCursor(Qt.CursorShape.PointingHandCursor)
        self.side_nav.setAccessibleName("Workspace")
        for glyph, title in _NAV_ITEMS:
            self.side_nav.addItem(QListWidgetItem(studio_icon(glyph), title))
        self.side_nav.currentRowChanged.connect(self._on_nav_changed)
        sb_lay.addWidget(self.side_nav, 1)

        # Quick Status Card at bottom of sidebar
        quick_card = QFrame()
        quick_card.setObjectName("sessionCard")
        quick_l = QVBoxLayout(quick_card)
        quick_l.setContentsMargins(10, 10, 10, 10)
        quick_l.setSpacing(7)
        quick_l.addWidget(make_label("Active session", "subsection"))
        self.side_voice_lbl = make_label("No voice loaded", "muted", word_wrap=True)
        self.side_device_lbl = make_label("Detecting device…", "muted", word_wrap=True)
        quick_l.addWidget(self.side_device_lbl)
        quick_l.addWidget(self.side_voice_lbl)

        q_btns = QHBoxLayout()
        q_btns.setSpacing(6)
        self.side_unload_btn = make_button("Unload", self._sidebar_unload_voice, tooltip="Unload voice model from VRAM")
        self.side_models_btn = make_button("Models", self._open_models_folder, tooltip="Open models/ folder")
        q_btns.addWidget(self.side_unload_btn, 1)
        q_btns.addWidget(self.side_models_btn, 1)
        quick_l.addLayout(q_btns)
        sb_lay.addWidget(quick_card)
        body.addWidget(sidebar_card)

        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)

        # Instantiate 6 Sidebar Pages (Dashboard + Audio Analyzer grouped in Advanced Stuff)
        self.page_training = TrainingPage(self.backend, self, compact=compact, initial_volume=self._volume)
        self.page_inference = InferencePage(self.backend, self, compact=compact, initial_volume=self._volume)
        self.page_tts = TTSPage(self.backend, self, compact=compact, initial_volume=self._volume)
        self.page_models = ModelsPage(self.backend, self, compact=compact)
        self.page_dashboard = DashboardPage(self.backend, self, compact=compact)
        self.page_analyzer = AnalyzerPage(self.backend, self, compact=compact, initial_volume=self._volume)
        self.page_advanced = AdvancedStuffPage(
            self.page_dashboard, self.page_analyzer, backend=self.backend, studio=self, compact=compact,
        )
        self.page_system = SystemPage(self.backend, self, compact=compact)

        self._pages = (
            self.page_training,
            self.page_inference,
            self.page_tts,
            self.page_models,
            self.page_advanced,
            self.page_system,
        )
        for p in self._pages:
            self.stack.addWidget(p)
        self._accents = [SelectionAccent(self.side_nav)]
        self._accents.extend(SelectionAccent(bar) for bar in self.stack.findChildren(QTabBar))

        # Wire cross-page signals
        self.page_inference.voice_changed.connect(self._on_voice_changed)
        self.page_inference.voice_loading_changed.connect(self.page_tts.set_voice_loading)
        self.page_inference.models_refreshed.connect(self._on_inference_models_refreshed)
        self.page_tts.voice_select_requested.connect(self.page_inference.select_voice)
        self.page_tts.voice_unload_requested.connect(self.page_inference.unload_voice)
        self.page_tts.voice_refresh_requested.connect(self._on_models_or_training_updated)
        self.page_training.model_name_changed.connect(self.page_dashboard.sync_model_name)
        self.page_training.training_finished.connect(self._on_models_or_training_updated)
        self.page_training.downloads_requested.connect(self._open_training_downloads)
        self.page_advanced.downloads.models_changed.connect(self.page_training.refresh_downloaded_weights)
        self.page_models.models_changed.connect(self._on_models_or_training_updated)
        self.page_system.restart_requested.connect(self._request_exit_code)

        self.side_nav.setCurrentRow(0)

        # --- Bottom Global Progress & Status Bar ---
        bottom_card = QFrame()
        bottom_card.setObjectName("statusBar")
        bottom_lay = QVBoxLayout(bottom_card)
        bottom_lay.setContentsMargins(0, 0, 0, 0)
        bottom_lay.setSpacing(6)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        bottom_lay.addWidget(self.progress_bar)

        self.progress_anim = QPropertyAnimation(self.progress_bar, b"value", self)
        self.progress_anim.setDuration(145)
        self.progress_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.metrics_badge = make_badge("Initializing", "badgeWarn")
        act_row.addWidget(self.metrics_badge)
        self.status_label = make_label("Starting Ilaria RVC…", "muted")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        act_row.addWidget(self.status_label, 1)

        self.progress_readout = make_label("", "brand")
        act_row.addWidget(self.progress_readout)
        console = make_button("Console", self._open_console_page)
        console.setIcon(studio_icon("console", 16))
        act_row.addWidget(console)
        bottom_lay.addLayout(act_row)
        root.addWidget(bottom_card)

        width = min(1360, available.width() - 32)
        height = min(870 if not compact else available.height() - 40, available.height() - 40)
        self.resize(width, height)
        self.move(
            available.x() + (available.width() - width) // 2,
            available.y() + max(4, (available.height() - height - 24) // 2),
        )
        if not smoke_test:
            geom = self.settings.value("geometry", b"")
            if geom:
                self.restoreGeometry(geom)

        self.log_bridge = _LogBridge(self)
        self.log_bridge.log_line.connect(self.page_system.append_log)

        if init_backend:
            QTimer.singleShot(60, self._start_backend_init)

    def _start_backend_init(self) -> None:
        self.set_global_activity("Loading PyTorch, CUDA, and RVC configuration…", 10, "Initializing", tone="badgeWarn")
        self._init_worker = BackendInitWorker(self.backend, preload_rmvpe_model=not self._smoke_test, parent=self)
        self._init_worker.ready.connect(self._on_backend_ready)
        self._init_worker.failed.connect(self._on_backend_failed)
        self._init_worker.start()

    def _on_backend_ready(self, summary: dict) -> None:
        ver = summary.get("version") or self._display_version or "unknown"
        gpu_name = summary.get("gpu_name", "CPU")
        cuda_ver = summary.get("cuda_version", "CPU")
        torch_ver = summary.get("torch_version", "")

        set_badge(self.badge_version, f"v{ver}", "badge")
        self.side_device_lbl.setText(f"{gpu_name} ({summary.get('device', 'cpu')})")
        self.side_device_lbl.setToolTip(f"PyTorch {torch_ver.split('+')[0]} · CUDA {cuda_ver}")

        for page in (
            self.page_training,
            self.page_inference,
            self.page_tts,
            self.page_models,
            self.page_dashboard,
            self.page_advanced.downloads,
            self.page_system,
        ):
            page.on_backend_ready(summary)

        self.page_advanced.set_active(self.stack.currentWidget() is self.page_advanced)
        self.set_global_activity(f"{gpu_name}  ·  PyTorch {torch_ver}", 0, "Ready", tone="badgeOk")
        logging.getLogger("ilaria.desktop").info("Ilaria RVC v%s ready on %s (%s).", ver, gpu_name, summary.get("device"))

        if self._smoke_test:
            QTimer.singleShot(200, self._finish_smoke_test)
        else:
            threading.Thread(target=self.backend.warm_default_voice, name="Warmup", daemon=True).start()

    def _on_backend_failed(self, detail: str) -> None:
        self.side_device_lbl.setText("Runtime: Backend error")
        self.set_global_activity("Backend initialization failed. See Console & Log.", 0, "Error", tone="badgeErr")
        self.page_system.append_log(detail, "error")
        if self._smoke_test:
            QApplication.exit(2)
        else:
            QMessageBox.critical(self, "Ilaria RVC — Initialization Error", detail[:1200])

    def _finish_smoke_test(self) -> None:
        for row in range(self.side_nav.count()):
            self.side_nav.setCurrentRow(row)
            if self.stack.widget(row) is self.page_advanced:
                for tab_idx in range(self.page_advanced.tabs.count()):
                    self.page_advanced.tabs.setCurrentIndex(tab_idx)
                    QApplication.processEvents()
                self.page_advanced.tabs.setCurrentIndex(0)
            QApplication.processEvents()
        self.side_nav.setCurrentRow(0)
        QApplication.processEvents()
        if self._screenshot_path:
            out = Path(self._screenshot_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            self.grab().save(str(out), "PNG")
        if self._screenshot_models_path:
            self.side_nav.setCurrentRow(self.stack.indexOf(self.page_models))
            QApplication.processEvents()
            area = self.page_models.tabs.widget(0)
            if hasattr(area, "verticalScrollBar"):
                sb = area.verticalScrollBar()
                if sb is not None:
                    sb.setValue(sb.maximum())
                QApplication.processEvents()
            out_m = Path(self._screenshot_models_path)
            out_m.parent.mkdir(parents=True, exist_ok=True)
            self.grab().save(str(out_m), "PNG")
        if self._screenshot_tts_path:
            self.side_nav.setCurrentRow(self.stack.indexOf(self.page_tts))
            QApplication.processEvents()
            out_t = Path(self._screenshot_tts_path)
            out_t.parent.mkdir(parents=True, exist_ok=True)
            self.grab().save(str(out_t), "PNG")
        self._force_closing = True
        self.close()
        QApplication.exit(0)

    def _on_nav_changed(self, row: int) -> None:
        if 0 <= row < self.stack.count():
            self.page_heading.setText(_NAV_ITEMS[row][1])
            self.stack.setCurrentIndex(row)
            self.page_advanced.set_active(self.stack.widget(row) is self.page_advanced)

    def _open_training_downloads(self, embedder: str) -> None:
        page = self.page_advanced
        page.tabs.setCurrentWidget(page.downloads)
        self.side_nav.setCurrentRow(self.stack.indexOf(page))
        page.downloads.focus_download(embedder)

    def _on_voice_changed(self, info: dict) -> None:
        sid = info.get("sid", "")
        if info.get("loaded") and sid:
            self.side_voice_lbl.setText(f"Voice: {sid}")
        elif info.get("error"):
            self.side_voice_lbl.setText("Voice: Load error")
        else:
            self.side_voice_lbl.setText("No voice loaded")
        self.page_tts.sync_voice_info(info)

    def _on_inference_models_refreshed(self, models: list, indexes: list) -> None:
        self.page_tts.set_models(models, self.page_inference.voice_combo.currentText())
        self.page_tts.refresh_indexes(indexes)

    def _on_models_or_training_updated(self) -> None:
        if not self.backend.initialized:
            return
        models, indexes = self.backend.list_models_and_indexes()
        self.page_inference.refresh_models(models, indexes)
        self.page_tts.set_models(models, self.page_inference.voice_combo.currentText())
        self.page_tts.refresh_indexes(indexes)
        self.page_models.refresh_model_lists(models, indexes)
        self.page_dashboard.refresh_experiments()
        self.page_training._sync_training_controls()

    def _sidebar_unload_voice(self) -> None:
        self.page_inference.unload_voice()

    def _open_models_folder(self) -> None:
        p = self.backend.project_root / "models"
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(p.resolve())])

    def _open_console_page(self) -> None:
        self.side_nav.setCurrentRow(self.stack.indexOf(self.page_system))
        self.page_system.show_console_tab()

    def set_progress(self, pct: float) -> None:
        val = max(0, min(1000, int(round(float(pct) * 10.0))))
        self.progress_readout.setText(f"{val / 10:g}%" if val else "")
        if self.progress_anim.state() == QPropertyAnimation.State.Running and self.progress_anim.endValue() == val:
            return
        self.progress_anim.stop()
        if val <= self.progress_bar.value() or not motion_enabled(self):
            self.progress_bar.setValue(val)
            return
        self.progress_anim.setStartValue(self.progress_bar.value())
        self.progress_anim.setEndValue(val)
        self.progress_anim.start()

    def set_global_activity(self, status_text: str, pct: float, badge_text: str, tone: str = "badge") -> None:
        self.status_label.setText(status_text)
        self.status_label.setToolTip(status_text)
        self.set_progress(pct)
        set_badge(self.metrics_badge, badge_text, tone)

    def _toggle_fullscreen(self) -> None:
        self.setWindowState(self.windowState() ^ Qt.WindowState.WindowFullScreen)

    def _request_exit_code(self, code: int) -> None:
        self._requested_exit_code = int(code)
        self.close()

    def _shutdown_all_qthreads(self, timeout_ms: int = 5000) -> None:
        seen: set[int] = set()
        threads: list[QThread] = []
        candidates: list[object] = list(self.findChildren(QThread))
        init_w = getattr(self, "_init_worker", None)
        if isinstance(init_w, QThread):
            candidates.append(init_w)
        for t in candidates:
            if isinstance(t, QThread) and id(t) not in seen:
                seen.add(id(t))
                threads.append(t)

        running: list[QThread] = []
        for t in threads:
            try:
                if t.isRunning():
                    t.requestInterruption()
                    t.quit()
                    running.append(t)
            except RuntimeError:
                pass

        deadline = time.monotonic() + (timeout_ms / 1000.0)
        for t in running:
            remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
            try:
                if t.isRunning():
                    t.wait(remaining_ms)
            except RuntimeError:
                pass
            try:
                still_running = t.isRunning()
            except RuntimeError:
                still_running = False
            if still_running:
                try:
                    t.disconnect()
                except Exception:
                    pass
                try:
                    t.setParent(None)
                except Exception:
                    pass
                _DETACHED_THREADS.append(t)

    def closeEvent(self, event) -> None:
        if not self._force_closing and not self._smoke_test and self.backend.is_training_active():
            ans = QMessageBox.warning(
                self,
                "Training In Progress",
                "A model training job is currently running.\n"
                "Recommended: click 'Stop and Save' on the Training page so your checkpoint saves cleanly.\n\n"
                "Do you really want to terminate active processes and close now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                self._requested_exit_code = 0
                event.ignore()
                return

        if not self._smoke_test:
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("preview_volume", self._volume)

        for p in (self.page_training, self.page_inference, self.page_tts, self.page_advanced):
            p.cleanup()
        if self.backend.initialized:
            self.backend.stop_tensorboard()
            self.backend.gate.terminate_children()
        self._shutdown_all_qthreads()

        event.accept()
        if self._requested_exit_code:
            QApplication.exit(self._requested_exit_code)


def _watch_launcher_requests(window):
    if os.name != "nt" or os.environ.get("ILARIA_RVC_DESKTOP_LAUNCHER") != "1":
        return

    from ctypes import wintypes
    from rvc_backend import RESTART_UI

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenEventW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    handles = [
        (kernel.OpenEventW(0x00100000, False, r"Local\IlariaRVCDesktop.Close"), 0),
        (kernel.OpenEventW(0x00100000, False, r"Local\IlariaRVCDesktop.Restart"), RESTART_UI),
    ]
    handles = [(handle, code) for handle, code in handles if handle]
    if not handles:
        return
    timer = QTimer(window)
    timer.setInterval(150)

    def poll():
        for handle, code in handles:
            if kernel.WaitForSingleObject(handle, 0) == 0:
                timer.stop()
                window.raise_()
                window.activateWindow()
                window._request_exit_code(code)
                if window.isVisible():
                    timer.start()
                break

    def cleanup():
        timer.stop()
        for handle, _ in handles:
            kernel.CloseHandle(handle)

    timer.timeout.connect(poll)
    QApplication.instance().aboutToQuit.connect(cleanup)
    timer.start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ilaria RVC Desktop")
    parser.add_argument("--smoke-test", action="store_true", help="Verify initialization and all sidebar pages, then exit")
    parser.add_argument("--screenshot", default="", help="Optional PNG path to save window grab during smoke test")
    parser.add_argument("--screenshot-models", default="", help="Optional PNG path to capture Models page during smoke test")
    parser.add_argument("--screenshot-tts", default="", help="Optional PNG path to capture TTS page during smoke test")
    args, unknown = parser.parse_known_args(argv)

    out_tee, err_tee = _setup_logging()

    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("IlariaAI.IlariaRVC.Desktop")
        except Exception:
            pass

    app = QApplication([sys.argv[0], *unknown])
    app.setApplicationName("Ilaria RVC")
    app.setOrganizationName("IlariaAI")
    app.setStyleSheet(load_stylesheet())

    win = Studio(
        smoke_test=args.smoke_test,
        screenshot_path=args.screenshot,
        screenshot_models_path=args.screenshot_models,
        screenshot_tts_path=args.screenshot_tts,
    )
    out_tee.add_callback(lambda txt, tone: win.log_bridge.log_line.emit(txt, tone))
    err_tee.add_callback(lambda txt, tone: win.log_bridge.log_line.emit(txt, tone))

    win.show()
    if not args.smoke_test:
        _watch_launcher_requests(win)
    rc = app.exec()
    exit_code = win._requested_exit_code or rc
    out_tee.clear_callbacks()
    err_tee.clear_callbacks()
    win.deleteLater()
    app.processEvents()
    del win
    gc.collect()
    del app
    gc.collect()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
