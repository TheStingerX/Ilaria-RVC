"""Training dashboard, live metrics, TensorBoard and diagnostics in Advanced Stuff."""
from __future__ import annotations

import webbrowser

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rvc_backend import RVCBackend
from theme import configure_combo, make_button, make_label, make_scroll_tab, make_subcard
from workers import CallableWorker


class DashboardPage(QWidget):
    """Training Metrics Charts, Live Monitor, TensorBoard & Diagnostic Report."""

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._metrics_worker: CallableWorker | None = None
        self._tb_worker: CallableWorker | None = None
        self._tb_url: str | None = None
        self._plot_pixmap: QPixmap | None = None
        self._chart_width = 0
        self._chart_resize = QTimer(self)
        self._chart_resize.setSingleShot(True)
        self._chart_resize.timeout.connect(self._render_chart)
        self._live_keys: tuple[str, ...] = ()
        self._live_labels: list[QLabel] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll, _content, lay = make_scroll_tab(compact)
        outer.addWidget(scroll, 1)

        # Model Selector Bar
        top_card, top_l = make_subcard("Training Metrics")
        bar = QHBoxLayout()
        bar.addWidget(make_label("Model", "muted"))
        self.exp_combo = configure_combo(QComboBox())
        self.exp_combo.setEditable(True)
        self.exp_combo.setAccessibleName("Training model")
        self.exp_combo.lineEdit().setPlaceholderText("Choose or enter a model name")
        bar.addWidget(self.exp_combo, 1)
        bar.addWidget(make_button("Refresh List", self.refresh_experiments))
        self.refresh_btn = make_button("Refresh Training Metrics", self.refresh_metrics, "primary")
        bar.addWidget(self.refresh_btn)
        top_l.addLayout(bar)
        self.status_lbl = make_label("Select a model to view its saved metrics. The live monitor follows the active training run.", "muted", word_wrap=True)
        top_l.addWidget(self.status_lbl)
        lay.addWidget(top_card)

        # Live Training Metrics Card
        live_card, live_l = make_subcard("Live Training Monitor")
        self.live_status_lbl = make_label("Idle — no active training detected.", "muted", word_wrap=True)
        live_l.addWidget(self.live_status_lbl)
        self.live_grid = QGridLayout()
        self.live_grid.setHorizontalSpacing(10)
        self.live_grid.setVerticalSpacing(8)
        for column in range(3):
            self.live_grid.setColumnStretch(column, 1)
        live_l.addLayout(self.live_grid)
        lay.addWidget(live_card)

        # Charts Card
        chart_card, chart_l = make_subcard("Epoch Duration & Loss Curves")
        self.chart_lbl = make_label("Click Refresh Training Metrics to load the charts.", "muted")
        self.chart_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.chart_lbl.installEventFilter(self)
        chart_l.addWidget(self.chart_lbl)
        lay.addWidget(chart_card)

        # Epochs Table Card
        tbl_card, tbl_l = make_subcard("Recent Completed Epochs")
        self.epoch_hint = make_label("Refresh the metrics to see the last 20 completed epochs.", "muted", word_wrap=True)
        tbl_l.addWidget(self.epoch_hint)
        self.epoch_table = QTableWidget(0, 4)
        self.epoch_table.setHorizontalHeaderLabels(["Epoch", "Total steps", "Seconds", "Steps/sec"])
        self.epoch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.epoch_table.verticalHeader().setVisible(False)
        self.epoch_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.epoch_table.setMinimumHeight(140)
        self.epoch_table.setMaximumHeight(220)
        self.epoch_table.hide()
        tbl_l.addWidget(self.epoch_table)
        lay.addWidget(tbl_card)

        # TensorBoard Card
        tb_card, tb_l = make_subcard("TensorBoard")
        tb_row = QHBoxLayout()
        self.tb_start_btn = make_button("Start TensorBoard", self._start_tb, "primary")
        self.tb_open_btn = make_button("Open in Browser", self._open_tb_browser)
        self.tb_open_btn.setEnabled(False)
        self.tb_stop_btn = make_button("Stop TensorBoard", self._stop_tb, "danger")
        tb_row.addWidget(self.tb_start_btn)
        tb_row.addWidget(self.tb_open_btn)
        tb_row.addWidget(self.tb_stop_btn)
        tb_row.addStretch()
        tb_l.addLayout(tb_row)
        self.tb_status_lbl = make_label("TensorBoard is stopped.", "muted", word_wrap=True)
        tb_l.addWidget(self.tb_status_lbl)
        lay.addWidget(tb_card)

        # Diagnostic Report Card
        diag_card, diag_l = make_subcard("Diagnostic Report")
        d_row = QHBoxLayout()
        d_row.addWidget(make_button("Generate Diagnostic Report", self._generate_diagnostic, "primary"))
        d_row.addWidget(make_button("Copy Report", self._copy_diagnostic))
        d_row.addStretch()
        diag_l.addLayout(d_row)
        self.diag_box = QPlainTextEdit()
        self.diag_box.setObjectName("mono")
        self.diag_box.setReadOnly(True)
        self.diag_box.setMinimumHeight(180)
        self.diag_box.setMaximumHeight(340)
        diag_l.addWidget(self.diag_box)
        lay.addWidget(diag_card)

        lay.addStretch()

        self.live_timer = QTimer(self)
        self.live_timer.setInterval(2000)
        self.live_timer.timeout.connect(self.poll_live_metrics)
        self._first_poll = QTimer(self)
        self._first_poll.setSingleShot(True)
        self._first_poll.timeout.connect(self.poll_live_metrics)

    def on_backend_ready(self, summary: dict) -> None:
        self.refresh_experiments(summary.get("experiments"))

    def set_active(self, active: bool) -> None:
        if not active or not self.backend.initialized:
            self._first_poll.stop()
            self.live_timer.stop()
        elif not self.live_timer.isActive():
            # Don't read a log when the user is just passing through to another tab.
            self._first_poll.start(120)
            self.live_timer.start()

    def sync_model_name(self, name: str) -> None:
        if name:
            self.exp_combo.setCurrentText(name)

    def refresh_experiments(self, experiments=None) -> None:
        if not self.backend.initialized:
            return
        items = experiments if isinstance(experiments, (list, tuple)) else self.backend.list_experiments()
        cur = self.exp_combo.currentText().strip()
        self.exp_combo.clear()
        self.exp_combo.addItems(items)
        if cur:
            self.exp_combo.setCurrentText(cur)

    def refresh_metrics(self) -> None:
        if not self.backend.initialized or (self._metrics_worker and self._metrics_worker.isRunning()):
            return
        name = self.exp_combo.currentText().strip()
        self.refresh_btn.setEnabled(False)
        self.status_lbl.setText(f"Loading metrics for {name or '…'}…")
        self._metrics_worker = CallableWorker(self.backend.get_training_metrics, name, parent=self)

        def _ok(res):
            status, png_bytes, rows = res
            self.status_lbl.setText(status)
            pix = QPixmap()
            if png_bytes and pix.loadFromData(png_bytes):
                self._plot_pixmap = pix
                self._chart_width = 0
                self.chart_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._render_chart()
            else:
                self._plot_pixmap = None
                self.chart_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                self.chart_lbl.setText("No chart data yet. Refresh once training has recorded metrics.")
            self.epoch_hint.setVisible(not rows)
            self.epoch_table.setVisible(bool(rows))
            if not rows:
                self.epoch_hint.setText("No completed epochs recorded yet.")
            self.epoch_table.setRowCount(len(rows))
            for r, row_vals in enumerate(rows):
                for c, val in enumerate(row_vals):
                    self.epoch_table.setItem(r, c, QTableWidgetItem("—" if val is None else str(val)))
            self.refresh_btn.setEnabled(True)

        def _err(msg):
            self.status_lbl.setText(msg)
            self.refresh_btn.setEnabled(True)

        self._metrics_worker.finished_ok.connect(_ok)
        self._metrics_worker.failed.connect(_err)
        self._metrics_worker.start()

    def _render_chart(self) -> None:
        if self._plot_pixmap is None:
            return
        target_w = max(1, min(880, self.chart_lbl.contentsRect().width()))
        if target_w != self._chart_width:
            self._chart_width = target_w
            self.chart_lbl.setPixmap(self._plot_pixmap.scaledToWidth(target_w, Qt.TransformationMode.SmoothTransformation))

    def eventFilter(self, watched, event) -> bool:
        # Follow the chart's actual available width, including scrollbar changes.
        if (event.type() == QEvent.Type.Resize and watched is self.chart_lbl
                and self._plot_pixmap is not None and not self._chart_resize.isActive()
                and event.size().width() != event.oldSize().width()):
            self._chart_resize.start(50)
        return super().eventFilter(watched, event)

    def poll_live_metrics(self) -> None:
        if not self.backend.initialized:
            return
        try:
            data = self.backend.get_live_training_metrics(self.exp_combo.currentText().strip())
        except Exception:
            data = {"status": "Live metrics are temporarily unavailable. Retrying…"}
        status = data.get("status", "")
        if status != self.live_status_lbl.text():
            self.live_status_lbl.setText(status)
        values = data.get("values") or []
        keys = tuple(str(key) for key, _ in values)
        if keys != self._live_keys:
            while self.live_grid.count():
                widget = self.live_grid.takeAt(0).widget()
                widget.hide()
                widget.deleteLater()
            self._live_keys = keys
            self._live_labels.clear()
            for idx, key in enumerate(keys):
                box, layout = make_subcard()
                layout.setContentsMargins(10, 8, 10, 8)
                layout.setSpacing(2)
                layout.addWidget(make_label(key, "muted", word_wrap=True))
                label = make_label("", "metricValue", word_wrap=True)
                layout.addWidget(label)
                self._live_labels.append(label)
                self.live_grid.addWidget(box, idx // 3, idx % 3)
        for label, (_, value) in zip(self._live_labels, values):
            text = str(value)
            if label.text() != text:
                label.setText(text)

    def _start_tb(self) -> None:
        if not self.backend.initialized or (self._tb_worker and self._tb_worker.isRunning()):
            return
        self.tb_start_btn.setEnabled(False)
        self.tb_status_lbl.setText("Starting TensorBoard…")
        self._tb_worker = CallableWorker(self.backend.start_tensorboard, parent=self)

        def _ok(url):
            self.tb_start_btn.setEnabled(True)
            self._tb_url = url
            if url:
                self.tb_open_btn.setEnabled(True)
                self.tb_status_lbl.setText(f"TensorBoard running at {url}")
            else:
                self.tb_open_btn.setEnabled(False)
                self.tb_status_lbl.setText("TensorBoard started, waiting for scalar metrics to appear.")

        def _err(msg):
            self.tb_start_btn.setEnabled(True)
            self.tb_status_lbl.setText(f"TensorBoard failed: {msg}")

        self._tb_worker.finished_ok.connect(_ok)
        self._tb_worker.failed.connect(_err)
        self._tb_worker.start()

    def _open_tb_browser(self) -> None:
        if self._tb_url:
            webbrowser.open(self._tb_url)

    def _stop_tb(self) -> None:
        if not self.backend.initialized:
            return
        msg = self.backend.stop_tensorboard()
        self._tb_url = None
        self.tb_open_btn.setEnabled(False)
        self.tb_status_lbl.setText(msg)

    def _generate_diagnostic(self) -> None:
        if not self.backend.initialized:
            return
        try:
            rep = self.backend.create_diagnostic_report(self.exp_combo.currentText().strip())
            self.diag_box.setPlainText(rep)
        except Exception as exc:
            self.diag_box.setPlainText(f"Could not create report: {exc}")

    def _copy_diagnostic(self) -> None:
        txt = self.diag_box.toPlainText()
        if txt:
            QApplication.clipboard().setText(txt)

    def cleanup(self) -> None:
        self.set_active(False)
        self._chart_resize.stop()
