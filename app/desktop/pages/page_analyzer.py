"""Sidebar Page 6: Audio Analyzer (levels, silence, spectrum, pitch, exportable reports)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from audio_player import WaveformAudioPlayer
from rvc_backend import RVCBackend
from theme import (
    CollapsibleSection,
    FluidMarkdownPanel,
    configure_combo,
    make_button,
    make_double_slider_row,
    make_label,
    make_scroll_tab,
    make_slider_row,
    make_subcard,
    make_switch_row,
)
from workers import GeneratorWorker

_OVERVIEW_COLS = [
    "File", "Result", "Format / codec", "Duration (s)", "Analyzed (s)",
    "Sample rate (Hz)", "Channels", "Peak (dBFS)", "RMS (dBFS)",
    "Silence (%)", "Near full scale (%)",
]
_CHANNEL_COLS = ["Channel", "Peak (dBFS)", "RMS (dBFS)", "DC offset (%)", "Near full scale (%)"]
_SILENCE_COLS = ["Start (s)", "End (s)", "Duration (s)"]


class AnalyzerPage(QWidget):
    """Compare up to 8 audio files for levels, silence, spectrum, and pitch."""

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, initial_volume: int = 80, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._worker: GeneratorWorker | None = None
        self._report_path: str | None = None
        self._plot_path: str | None = None
        self._plot_pix: QPixmap | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll, _content, lay = make_scroll_tab(compact)
        outer.addWidget(scroll, 1)

        # File Selection Card
        in_card, in_l = make_subcard("Audio Files to Analyze (up to 8)")
        self.files_list = QListWidget()
        self.files_list.setMinimumHeight(80)
        self.files_list.setMaximumHeight(125)
        in_l.addWidget(self.files_list)

        f_row = QHBoxLayout()
        f_row.addWidget(make_button("Add Audio Files…", self._add_files))
        f_row.addWidget(make_button("Remove Selected", self._remove_selected))
        f_row.addWidget(make_button("Clear", self.files_list.clear))
        f_row.addStretch()
        self.analyze_btn = make_button("Analyze Audio", self.run_analysis, "primary")
        self.save_report_btn = make_button("Save Report…", self._save_report)
        self.save_report_btn.setEnabled(False)
        f_row.addWidget(self.analyze_btn)
        f_row.addWidget(self.save_report_btn)
        in_l.addLayout(f_row)

        self.status_lbl = make_label("Add audio files, then click Analyze Audio. Original files are never changed.", "muted", word_wrap=True)
        in_l.addWidget(self.status_lbl)
        lay.addWidget(in_card)

        # Collapsible Settings
        self.cfg_sec = CollapsibleSection("Analysis Settings", expanded=False)
        c_l = self.cfg_sec.content_layout()

        t_grid = QGridLayout()
        t_grid.setHorizontalSpacing(10)
        t_grid.setVerticalSpacing(6)
        t_grid.addWidget(make_label("Start (s)", "muted"), 0, 0)
        t_grid.addWidget(make_label("End (s, 0 = auto)", "muted"), 0, 1)
        t_grid.addWidget(make_label("Report Format", "muted"), 0, 2)

        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0, 36000)
        self.start_spin.setDecimals(1)
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(0, 36000)
        self.end_spin.setDecimals(1)
        self.export_fmt_combo = configure_combo(QComboBox())
        self.export_fmt_combo.addItems(["ZIP", "CSV", "JSON", "None"])
        t_grid.addWidget(self.start_spin, 1, 0)
        t_grid.addWidget(self.end_spin, 1, 1)
        t_grid.addWidget(self.export_fmt_combo, 1, 2)
        c_l.addLayout(t_grid)

        s1_w, self.sil_db_slider, _ = make_slider_row("Silence threshold (dBFS)", -90, -10, -45, step=1, suffix=" dBFS")
        s2_w, _, self.min_sil_spin = make_double_slider_row("Minimum silence duration (s)", 0.05, 10.0, 0.3, step=0.05, decimals=2, suffix=" s")
        s3_w, _, self.clip_db_spin = make_double_slider_row("Near-full-scale threshold (dBFS)", -6.0, 0.0, -0.1, step=0.1, decimals=1, suffix=" dBFS")
        c_l.addWidget(s1_w)
        c_l.addWidget(s2_w)
        c_l.addWidget(s3_w)

        sp_grid = QGridLayout()
        sp_grid.setHorizontalSpacing(10)
        sp_grid.setVerticalSpacing(6)
        sp_grid.addWidget(make_label("Channel for Plots", "muted"), 0, 0)
        sp_grid.addWidget(make_label("Frequency Scale", "muted"), 0, 1)
        sp_grid.addWidget(make_label("FFT Window", "muted"), 0, 2)

        self.channel_combo = configure_combo(QComboBox())
        self.channel_combo.addItems(["Mix", "Left", "Right", "Side"])
        self.scale_combo = configure_combo(QComboBox())
        self.scale_combo.addItems(["Log", "Linear", "Mel"])
        self.nfft_combo = configure_combo(QComboBox())
        self.nfft_combo.addItems(["512", "1024", "2048", "4096"])
        self.nfft_combo.setCurrentText("1024")
        sp_grid.addWidget(self.channel_combo, 1, 0)
        sp_grid.addWidget(self.scale_combo, 1, 1)
        sp_grid.addWidget(self.nfft_combo, 1, 2)
        c_l.addLayout(sp_grid)

        db_w, self.db_range_slider, _ = make_slider_row("Spectrogram contrast (dB)", 30, 100, 70, step=5, suffix=" dB")
        c_l.addWidget(db_w)

        p_row, self.pitch_sw = make_switch_row("Estimate pitch (F0 contour)", "", checked=True)
        c_l.addWidget(p_row)

        f0_row = QHBoxLayout()
        f0_row.addWidget(make_label("Lowest pitch (Hz):", "muted"))
        self.pmin_spin = QSpinBox()
        self.pmin_spin.setRange(40, 1000)
        self.pmin_spin.setValue(70)
        f0_row.addWidget(self.pmin_spin)
        f0_row.addWidget(make_label("Highest pitch (Hz):", "muted"))
        self.pmax_spin = QSpinBox()
        self.pmax_spin.setRange(80, 1200)
        self.pmax_spin.setValue(650)
        f0_row.addWidget(self.pmax_spin)
        f0_row.addStretch()
        c_l.addLayout(f0_row)
        lay.addWidget(self.cfg_sec)

        # Results Tabs
        res_tabs = QTabWidget()
        res_tabs.setMinimumHeight(440)

        # Tab 1: Overview Table
        ov_w = QWidget()
        ov_l = QVBoxLayout(ov_w)
        ov_l.setContentsMargins(8, 8, 8, 8)
        self.overview_table = QTableWidget(0, len(_OVERVIEW_COLS))
        self.overview_table.setHorizontalHeaderLabels(_OVERVIEW_COLS)
        self.overview_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.overview_table.verticalHeader().setVisible(False)
        self.overview_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        ov_l.addWidget(self.overview_table)
        res_tabs.addTab(ov_w, "File Comparison")

        # Tab 2: Detailed View & Player
        det_scroll, _det_content, det_l = make_scroll_tab(compact)
        det_l.setContentsMargins(10, 10, 10, 10)
        det_l.setSpacing(10)
        self.detail_view = FluidMarkdownPanel("Run Analyze Audio to inspect detailed per-file measurements.")
        det_l.addWidget(self.detail_view)
        self.preview_player = WaveformAudioPlayer("Analyzed Audio Preview (up to 30s)", initial_volume=initial_volume)
        det_l.addWidget(self.preview_player)
        det_l.addStretch()
        res_tabs.addTab(det_scroll, "Detailed View && Player")

        # Tab 3: Spectrum Plot
        plt_w = QWidget()
        plt_l = QVBoxLayout(plt_w)
        plt_l.setContentsMargins(8, 8, 8, 8)
        plt_bar = QHBoxLayout()
        self.open_plot_btn = make_button("Open Full Plot", self._open_plot)
        self.open_plot_btn.setEnabled(False)
        plt_bar.addWidget(self.open_plot_btn)
        plt_bar.addStretch()
        plt_l.addLayout(plt_bar)
        self.plot_lbl = QLabel("No analysis plot generated yet.")
        self.plot_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        plt_l.addWidget(self.plot_lbl, 1)
        res_tabs.addTab(plt_w, "Spectrum && Waveform Plots")

        # Tab 4: Channels & Silences
        cs_w = QWidget()
        cs_l = QHBoxLayout(cs_w)
        cs_l.setContentsMargins(8, 8, 8, 8)
        cs_l.setSpacing(8)
        self.chan_table = QTableWidget(0, len(_CHANNEL_COLS))
        self.chan_table.setHorizontalHeaderLabels(_CHANNEL_COLS)
        self.chan_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.chan_table.verticalHeader().setVisible(False)
        self.chan_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.sil_table = QTableWidget(0, len(_SILENCE_COLS))
        self.sil_table.setHorizontalHeaderLabels(_SILENCE_COLS)
        self.sil_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.sil_table.verticalHeader().setVisible(False)
        self.sil_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        cs_l.addWidget(self.chan_table, 1)
        cs_l.addWidget(self.sil_table, 1)
        res_tabs.addTab(cs_w, "Channels && Silences")

        lay.addWidget(res_tabs, 1)

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Audio Files (up to 8)",
            str(self.backend.project_root),
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.opus *.m4a *.aac *.aiff);;All Files (*.*)",
        )
        existing = {self.files_list.item(i).text() for i in range(self.files_list.count())}
        for p in paths:
            if p not in existing and self.files_list.count() < 8:
                self.files_list.addItem(p)

    def _remove_selected(self) -> None:
        for item in self.files_list.selectedItems():
            self.files_list.takeItem(self.files_list.row(item))

    def run_analysis(self) -> None:
        if not self.backend.initialized or (self._worker and self._worker.isRunning()):
            return
        paths = [self.files_list.item(i).text() for i in range(self.files_list.count())]
        self._report_path = None
        self._plot_path = None
        self.save_report_btn.setEnabled(False)
        self.open_plot_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.studio.set_global_activity("Analyzing audio files…", 15, "Analyzing")

        self._worker = GeneratorWorker(
            self.backend.analyze_audio_files,
            paths,
            self.start_spin.value(),
            self.end_spin.value(),
            float(self.sil_db_slider.value()),
            self.min_sil_spin.value(),
            self.clip_db_spin.value(),
            self.channel_combo.currentText(),
            self.scale_combo.currentText(),
            int(self.nfft_combo.currentText()),
            float(self.db_range_slider.value()),
            self.pitch_sw.isChecked(),
            float(self.pmin_spin.value()),
            float(self.pmax_spin.value()),
            self.export_fmt_combo.currentText(),
            parent=self,
        )

        def _upd(item):
            status, rows, detail_md, ch_rows, sil_rows, plot_path, preview_path, export_path = item
            self.status_lbl.setText(str(status))

            self.overview_table.setRowCount(len(rows))
            for r, rvals in enumerate(rows):
                for c, val in enumerate(rvals):
                    self.overview_table.setItem(r, c, QTableWidgetItem("—" if val is None else str(val)))

            if detail_md:
                self.detail_view.set_markdown(detail_md)

            self.chan_table.setRowCount(len(ch_rows))
            for r, rvals in enumerate(ch_rows):
                for c, val in enumerate(rvals):
                    self.chan_table.setItem(r, c, QTableWidgetItem("—" if val is None else str(val)))

            self.sil_table.setRowCount(len(sil_rows))
            for r, rvals in enumerate(sil_rows):
                for c, val in enumerate(rvals):
                    self.sil_table.setItem(r, c, QTableWidgetItem("—" if val is None else str(val)))

            if plot_path and Path(plot_path).is_file():
                self._plot_path = str(plot_path)
                pix = QPixmap(self._plot_path)
                if not pix.isNull():
                    self._plot_pix = pix
                    self._render_plot()
                    self.open_plot_btn.setEnabled(True)

            if preview_path and Path(preview_path).is_file():
                self.preview_player.set_audio_path(preview_path, "Detailed Preview (<=30s)")

            if export_path and Path(export_path).is_file():
                self._report_path = str(export_path)
                self.save_report_btn.setEnabled(True)

        self._worker.update.connect(_upd)
        self._worker.finished_ok.connect(
            lambda _last: (
                self.analyze_btn.setEnabled(True),
                self.studio.set_global_activity("Audio analysis complete.", 100, "Done", tone="badgeOk"),
            )
        )
        self._worker.failed.connect(
            lambda msg: (
                self.status_lbl.setText(msg),
                self.analyze_btn.setEnabled(True),
                self.studio.set_global_activity("Analysis failed.", 0, "Error", tone="badgeErr"),
            )
        )
        self._worker.start()

    def _render_plot(self) -> None:
        if self._plot_pix and not self._plot_pix.isNull():
            w = max(460, min(920, self.width() - 80))
            self.plot_lbl.setPixmap(self._plot_pix.scaledToWidth(w, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_plot()

    def _save_report(self) -> None:
        if not self._report_path or not Path(self._report_path).is_file():
            return
        src = Path(self._report_path)
        dest, _ = QFileDialog.getSaveFileName(self, "Save Analysis Report", str(Path.home() / "Downloads" / src.name))
        if dest:
            shutil.copy2(src, dest)
            self.status_lbl.setText(f"Report saved to {dest}")

    def _open_plot(self) -> None:
        if self._plot_path and Path(self._plot_path).is_file() and os.name == "nt":
            os.startfile(self._plot_path)

    def set_volume(self, vol: int) -> None:
        self.preview_player.set_volume(vol)

    def cleanup(self) -> None:
        self.preview_player.cleanup()
