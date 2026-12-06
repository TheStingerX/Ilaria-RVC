"""Sidebar Page 7: System Hub (PC Training Advisor, Updates & App, Console & Log)."""
from __future__ import annotations

from datetime import datetime
import html
import re
import os
from pathlib import Path
import subprocess

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from rvc_backend import RESTART_FOR_UPDATE, RESTART_UI, RVCBackend
from theme import (
    FluidMarkdownPanel,
    configure_combo,
    make_badge,
    make_button,
    make_label,
    make_scroll_tab,
    make_subcard,
    set_badge,
)
from workers import CallableWorker, GeneratorWorker

_LOG_TONE_COLORS = {
    "muted": "#8e95ae",
    "info": "#eef0fa",
    "accent": "#b6a5ff",
    "ok": "#7ee2b8",
    "warning": "#f5c97a",
    "error": "#ff8aa3",
}


class SystemPage(QWidget):
    """PC Training Advisor, Application Updates, Quick Folders, and Console Output."""

    restart_requested = Signal(int)

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._hardware_snapshot: dict | None = None
        self._scan_worker: CallableWorker | None = None
        self._upd_check_worker: CallableWorker | None = None
        self._upd_dl_worker: GeneratorWorker | None = None
        self._release_history: list[tuple[str, str]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_advisor_tab(compact)
        self._build_updates_app_tab(compact)
        self._build_console_tab(compact)

    def _build_advisor_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        ctrl_card, ctrl_l = make_subcard("PC Training Advisor")
        ctrl_l.addWidget(
            make_label(
                "Reads local CPU, RAM, disk, PyTorch/CUDA runtime and GPUs to estimate conservative starting settings. Never alters Training controls automatically.",
                "muted",
                word_wrap=True,
            )
        )
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.addWidget(make_label("Sample Rate", "muted"), 0, 0)
        grid.addWidget(make_label("Precision", "muted"), 0, 1)
        grid.addWidget(make_label("GPU to Evaluate", "muted"), 0, 2)

        self.adv_sr_combo = configure_combo(QComboBox())
        self.adv_sr_combo.addItems(["32k", "40k", "48k"])
        self.adv_prec_combo = configure_combo(QComboBox())
        self.adv_prec_combo.addItems(["Auto", "BF16", "FP32", "FP16"])
        self.adv_gpu_combo = configure_combo(QComboBox())
        self.adv_gpu_combo.addItem("Auto (largest compatible GPU)")
        for cb in (self.adv_sr_combo, self.adv_prec_combo, self.adv_gpu_combo):
            cb.currentIndexChanged.connect(self._refresh_advice_only)
        grid.addWidget(self.adv_sr_combo, 1, 0)
        grid.addWidget(self.adv_prec_combo, 1, 1)
        grid.addWidget(self.adv_gpu_combo, 1, 2)
        ctrl_l.addLayout(grid)

        row = QHBoxLayout()
        self.scan_btn = make_button("Scan PC && Suggest Settings", self.run_hardware_scan, "primary")
        self.adv_status_lbl = make_label("Click Scan PC & Suggest Settings to inspect this computer.", "muted", word_wrap=True)
        row.addWidget(self.scan_btn)
        row.addWidget(self.adv_status_lbl, 1)
        ctrl_l.addLayout(row)
        lay.addWidget(ctrl_card)

        hw_card, hw_l = make_subcard("Detected Hardware")
        self.adv_hw_view = FluidMarkdownPanel(
            "Click Scan PC & Suggest Settings above to detect CPU, RAM, disk, PyTorch/CUDA and GPUs."
        )
        hw_l.addWidget(self.adv_hw_view)
        lay.addWidget(hw_card)

        rec_card, rec_l = make_subcard("Recommended Starting Settings")
        self.adv_rec_view = FluidMarkdownPanel(
            "Recommended starting settings will appear here after scanning."
        )
        rec_l.addWidget(self.adv_rec_view)
        lay.addWidget(rec_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "PC Training Advisor")

    def _build_updates_app_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        upd_card, upd_l = make_subcard("Ilaria RVC Updates & Application")
        top_r = QHBoxLayout()
        top_r.addWidget(make_label("Installed version:", "muted"))
        self.version_badge = make_badge("checking…", "badge")
        top_r.addWidget(self.version_badge)
        top_r.addStretch()
        self.check_upd_btn = make_button("Check for Updates", self.check_for_updates, "primary")
        self.install_upd_btn = make_button("Download && Restart", self._download_and_restart, "primary")
        self.install_upd_btn.setVisible(False)
        self.restart_btn = make_button("Restart Desktop UI", lambda: self.restart_requested.emit(RESTART_UI))
        top_r.addWidget(self.check_upd_btn)
        top_r.addWidget(self.install_upd_btn)
        top_r.addWidget(self.restart_btn)
        upd_l.addLayout(top_r)

        self.upd_status_lbl = make_label("Ready.", "muted", word_wrap=True)
        upd_l.addWidget(self.upd_status_lbl)

        self.upd_notes_view = FluidMarkdownPanel("")
        self.upd_notes_view.setVisible(False)
        upd_l.addWidget(self.upd_notes_view)
        lay.addWidget(upd_card)

        # Quick Folders & Classic Web UI
        fol_card, fol_l = make_subcard("Workspace Folders & Classic Web UI")
        f_row = QHBoxLayout()
        f_row.addWidget(make_button("Open models/", lambda: self._open_folder(self.backend.project_root / "models")))
        f_row.addWidget(make_button("Open datasets/", lambda: self._open_folder(self.backend.app_root / "datasets")))
        f_row.addWidget(make_button("Open logs/", lambda: self._open_folder(self.backend.app_root / "logs")))
        f_row.addWidget(make_button("Open InferOutput/", lambda: self._open_folder(self.backend.app_root / "InferOutput")))
        f_row.addStretch()
        f_row.addWidget(make_button("Launch Classic Web UI (Gradio)", self._launch_classic_webui))
        fol_l.addLayout(f_row)
        lay.addWidget(fol_card)

        # Release History
        hist_card, hist_l = make_subcard("Release History")
        hr = QHBoxLayout()
        hr.addWidget(make_label("Version:", "muted"))
        self.rel_combo = configure_combo(QComboBox())
        self.rel_combo.currentIndexChanged.connect(self._on_release_selected)
        hr.addWidget(self.rel_combo, 1)
        hist_l.addLayout(hr)

        self.rel_view = FluidMarkdownPanel("Select a version above to view release notes.")
        hist_l.addWidget(self.rel_view)
        lay.addWidget(hist_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Updates && App")

    def _build_console_tab(self, compact: bool) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        bar = QHBoxLayout()
        bar.addWidget(make_label("Application & Backend Console", "subsection"))
        bar.addStretch()
        self.autoscroll_cb = QCheckBox("Auto-scroll")
        self.autoscroll_cb.setChecked(True)
        bar.addWidget(self.autoscroll_cb)
        self.copy_log_btn = make_button("Copy Log", self._copy_console)
        self.copy_log_btn.setMinimumWidth(self.copy_log_btn.sizeHint().width())
        bar.addWidget(self.copy_log_btn)
        self.copy_log_feedback = make_badge("", "badgeOk")
        self.copy_log_feedback.hide()
        bar.addWidget(self.copy_log_feedback)
        opacity = QGraphicsOpacityEffect(self.copy_log_feedback)
        opacity.setOpacity(0)
        self.copy_log_feedback.setGraphicsEffect(opacity)
        self.copy_log_animation = QPropertyAnimation(opacity, b"opacity", self)
        self.copy_log_animation.setDuration(190)
        self.copy_log_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.copy_log_reset = QTimer(self)
        self.copy_log_reset.setSingleShot(True)
        self.copy_log_reset.timeout.connect(self._reset_copy_feedback)
        bar.addWidget(make_button("Export…", self._export_console))
        bar.addWidget(make_button("Clear", self._clear_console))
        lay.addLayout(bar)

        self.console_box = QPlainTextEdit()
        self.console_box.setObjectName("mono")
        self.console_box.setReadOnly(True)
        self.console_box.setMaximumBlockCount(4000)
        lay.addWidget(self.console_box, 1)
        self.tabs.addTab(w, "Console && Log")

    def on_backend_ready(self, summary: dict) -> None:
        version = summary.get("version")
        set_badge(self.version_badge, f"v{version}" if version else "Version unavailable",
                  "badgeOk" if version else "badgeWarn")
        try:
            self._release_history = self.backend.get_release_history()
            self.rel_combo.clear()
            self.rel_combo.addItems([r for r, _ in self._release_history])
            if self._release_history:
                self._on_release_selected(0)
        except Exception:
            pass
        if not getattr(self.studio, "_smoke_test", False):
            self.check_for_updates(silent=True)

    def _on_release_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._release_history):
            _, details = self._release_history[idx]
            self.rel_view.set_markdown(details)

    def run_hardware_scan(self) -> None:
        if not self.backend.initialized or (self._scan_worker and self._scan_worker.isRunning()):
            return
        self.scan_btn.setEnabled(False)
        self.adv_status_lbl.setText("Scanning local hardware and CUDA runtime…")
        self._scan_worker = CallableWorker(
            self.backend.scan_hardware,
            self.adv_sr_combo.currentText(),
            self.adv_prec_combo.currentText(),
            self.adv_gpu_combo.currentText(),
            parent=self,
        )

        def _ok(res: dict):
            self._hardware_snapshot = res["snapshot"]
            self.adv_gpu_combo.blockSignals(True)
            self.adv_gpu_combo.clear()
            self.adv_gpu_combo.addItems(res["gpu_choices"])
            self.adv_gpu_combo.setCurrentText(res["selected_gpu"])
            self.adv_gpu_combo.blockSignals(False)
            self.adv_status_lbl.setText(res["status"])
            self.adv_hw_view.set_markdown(res["hardware_md"])
            self.adv_rec_view.set_markdown(res["advice_md"])
            self.scan_btn.setEnabled(True)

        def _err(msg: str):
            self.adv_status_lbl.setText(f"PC check failed: {msg}")
            self.scan_btn.setEnabled(True)

        self._scan_worker.finished_ok.connect(_ok)
        self._scan_worker.failed.connect(_err)
        self._scan_worker.start()

    def _refresh_advice_only(self, *_args) -> None:
        if not self.backend.initialized or not self._hardware_snapshot:
            return
        try:
            status, advice_md = self.backend.refresh_hardware_advice(
                self._hardware_snapshot,
                self.adv_sr_combo.currentText(),
                self.adv_prec_combo.currentText(),
                self.adv_gpu_combo.currentText(),
            )
            self.adv_status_lbl.setText(status)
            self.adv_rec_view.set_markdown(advice_md)
        except Exception as exc:
            self.adv_status_lbl.setText(str(exc))

    def check_for_updates(self, silent: bool = False) -> None:
        if not self.backend.initialized or (self._upd_check_worker and self._upd_check_worker.isRunning()):
            return
        self.check_upd_btn.setEnabled(False)
        if not silent:
            self.upd_status_lbl.setText("Checking for updates…")
        self._upd_check_worker = CallableWorker(self.backend.check_updates, parent=self)

        def _ok(res: dict):
            self.check_upd_btn.setEnabled(True)
            self.upd_status_lbl.setText(res["message"])
            notes_md = (res["notes"] or "").strip()
            self.upd_notes_view.set_markdown(notes_md)
            self.upd_notes_view.setVisible(bool(notes_md))
            self.install_upd_btn.setVisible(bool(res["available"]))

        def _err(msg: str):
            self.check_upd_btn.setEnabled(True)
            self.upd_status_lbl.setText(f"Could not check for updates: {msg}")
            self.install_upd_btn.setVisible(False)

        self._upd_check_worker.finished_ok.connect(_ok)
        self._upd_check_worker.failed.connect(_err)
        self._upd_check_worker.start()

    def _download_and_restart(self) -> None:
        if not self.backend.initialized or (self._upd_dl_worker and self._upd_dl_worker.isRunning()):
            return
        self.install_upd_btn.setEnabled(False)
        self._upd_dl_worker = GeneratorWorker(self.backend.download_and_prepare_update, parent=self)

        def _upd(item):
            msg, should_restart = item
            self.upd_status_lbl.setText(str(msg))
            if should_restart:
                self.restart_requested.emit(RESTART_FOR_UPDATE)

        self._upd_dl_worker.update.connect(_upd)
        self._upd_dl_worker.finished_ok.connect(lambda _: self.install_upd_btn.setEnabled(True))
        self._upd_dl_worker.failed.connect(lambda m: (self.upd_status_lbl.setText(m), self.install_upd_btn.setEnabled(True)))
        self._upd_dl_worker.start()

    def _open_folder(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(folder.resolve())])

    def _launch_classic_webui(self) -> None:
        bat = self.backend.project_root / "app" / "ILARIA_RVC.bat"
        if bat.is_file() and os.name == "nt":
            subprocess.Popen(["cmd", "/c", str(bat)], cwd=str(self.backend.project_root))
            self.append_log("Launched classic Gradio Web UI via app/ILARIA_RVC.bat.", "accent")

    def append_log(self, text: str, tone: str = "info") -> None:
        color = _LOG_TONE_COLORS.get(tone, _LOG_TONE_COLORS["info"])
        stamp = datetime.now().strftime("%H:%M:%S")
        for line in str(text).splitlines():
            if not line.strip() or any(message in line for message in (
                "[INFO] fairseq.tasks.hubert_pretraining: current directory",
                "[INFO] fairseq.tasks.hubert_pretraining: HubertPretrainingTask Config",
            )):
                continue
            if "fairseq.models.hubert.hubert: HubertModel Config" in line:
                line = "HuBERT model configured. Full settings are in studio.log."
            timestamp = re.match(r"^\d{4}-\d{2}-\d{2} (\d{2}:\d{2}:\d{2}),\d{3} (.*)$", line)
            if timestamp:
                line_stamp, line = timestamp.groups()
            else:
                line_stamp = stamp
            safe = html.escape(f"[{line_stamp}] {line}")
            self.console_box.appendHtml(f'<span style="color:{color};">{safe}</span>')
        if self.autoscroll_cb.isChecked():
            sb = self.console_box.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())

    def show_console_tab(self) -> None:
        self.tabs.setCurrentIndex(2)

    def _copy_console(self) -> None:
        text = self.console_box.toPlainText()
        clipboard = QApplication.clipboard()
        if text:
            clipboard.setText(text)
        copied = bool(text) and clipboard.text() == text
        feedback = ("Logs copied to clipboard" if copied else
                    "Clipboard copy failed" if text else "No logs to copy")
        self.copy_log_btn.setText("Copied!" if copied else "Copy Log")
        self.copy_log_feedback.setObjectName("badgeOk" if copied else "badgeWarn")
        style = self.copy_log_feedback.style()
        style.unpolish(self.copy_log_feedback)
        style.polish(self.copy_log_feedback)
        self.copy_log_feedback.setText(feedback)
        self.copy_log_feedback.show()
        self.copy_log_animation.stop()
        self.copy_log_animation.setStartValue(0.0)
        self.copy_log_animation.setEndValue(1.0)
        self.copy_log_animation.start()
        self.copy_log_reset.start(2200)

    def _reset_copy_feedback(self) -> None:
        self.copy_log_feedback.hide()
        self.copy_log_btn.setText("Copy Log")

    def _export_console(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Console Log", str(Path.home() / "Downloads" / "ilaria_rvc_console.txt"), "Text Files (*.txt)"
        )
        if path:
            Path(path).write_text(self.console_box.toPlainText(), encoding="utf-8")

    def _clear_console(self) -> None:
        self.console_box.clear()
