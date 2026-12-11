"""Advanced tools for monitoring, analyzing audio and installing training assets."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QCompleter,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from theme import (
    FluidMarkdownPanel,
    configure_combo,
    make_badge,
    make_button,
    make_label,
    make_scroll_tab,
    make_subcard,
)
from workers import GeneratorWorker, extract_percentage


class TrainingDownloads(QWidget):
    """Keep downloads running when the user changes tabs or workspaces."""

    models_changed = Signal()

    def __init__(self, backend, studio, compact: bool):
        super().__init__()
        self.backend = backend
        self.studio = studio
        self._worker = None
        self._ready = False
        self._installed = False
        self._rates = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.scroll, _, layout = make_scroll_tab(compact)
        root.addWidget(self.scroll)
        layout.setSpacing(12 if compact else 16)

        embedders, em = make_subcard()
        title = QHBoxLayout()
        title.addWidget(make_label("Download Embedders", "section"))
        title.addWidget(make_badge("RVC v2"))
        title.addStretch()
        em.addLayout(title)
        em.addWidget(make_label(
            "ContentVec is included. Choose another embedder if your model needs it.",
            "muted", word_wrap=True,
        ))
        self.em_choice_combo = configure_combo(QComboBox())
        self.em_choice_combo.setAccessibleName("Optional embedder")
        self.em_choice_combo.setPlaceholderText("Loading embedders…")
        self.em_choice_combo.currentTextChanged.connect(self._embedder_changed)
        self.em_btn = make_button("Download Embedder", self._run_embedder_download, "primary")
        em.addLayout(self._picker(self.em_choice_combo, self.em_btn))
        self.em_log = self._status_label()
        em.addWidget(self.em_log)
        layout.addWidget(embedders)

        pairs, pt = make_subcard()
        sources = QHBoxLayout()
        sources.addWidget(make_label("Download Pretrained Pairs", "section"))
        sources.addStretch()
        self.catalog_btn = make_button("Recommended", object_name="chip")
        self.link_btn = make_button("Hugging Face URL", object_name="chip")
        group = QButtonGroup(self)
        for button in (self.catalog_btn, self.link_btn):
            button.setCheckable(True)
            group.addButton(button)
            sources.addWidget(button)
        pt.addLayout(sources)

        self.catalog = QWidget()
        self.catalog.setObjectName("transparent")
        rec = QVBoxLayout(self.catalog)
        rec.setContentsMargins(0, 0, 0, 0)
        rec.addWidget(make_label(
            "Choose a pair that matches your sample rate, vocoder and embedder.",
            "muted", word_wrap=True,
        ))
        filters = QHBoxLayout()
        filters.setSpacing(6)
        self.rate_group = QButtonGroup(self)
        for rate in (0, 32000, 40000, 44100, 48000):
            name = f"{rate / 1000:g} kHz" if rate else "All rates"
            button = make_button(name, object_name="chip")
            button.setCheckable(True)
            self.rate_group.addButton(button, rate)
            filters.addWidget(button)
        self.rate_group.button(0).setChecked(True)
        self.rate_group.idClicked.connect(self._filter_pairs)
        filters.addStretch()
        self.pair_count = make_label("", "muted")
        filters.addWidget(self.pair_count)
        rec.addLayout(filters)
        self.rec_combo = configure_combo(QComboBox())
        self.rec_combo.setAccessibleName("Recommended pretrained pair")
        self.rec_combo.setEditable(True)
        self.rec_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.rec_combo.lineEdit().setPlaceholderText("Loading recommended pairs…")
        self.rec_combo.lineEdit().setClearButtonEnabled(True)
        completer = self.rec_combo.completer()
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        if completer.popup() is not None:
            completer.popup().setObjectName("outputFormats")
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.rec_combo.currentTextChanged.connect(self._recommended_changed)
        self.rec_btn = make_button("Download G + D", self._run_recommended_download, "primary")
        rec.addLayout(self._picker(self.rec_combo, self.rec_btn))
        self.rec_details = FluidMarkdownPanel()
        self.rec_details.hide()
        rec.addWidget(self.rec_details)
        pt.addWidget(self.catalog)

        self.links = QWidget()
        self.links.setObjectName("transparent")
        links = QGridLayout(self.links)
        links.setContentsMargins(0, 0, 0, 0)
        links.setHorizontalSpacing(10)
        links.setColumnStretch(0, 1)
        links.setColumnStretch(1, 1)
        self.pt_url_edit = QLineEdit()
        self.pt_url_edit.setPlaceholderText("https://huggingface.co/author/pretrained")
        self.pt_d_edit = QLineEdit()
        self.pt_d_edit.setPlaceholderText("Leave empty to find the matching file")
        for col, (title, field) in enumerate((
            ("Public repository, ZIP or G .pth link", self.pt_url_edit),
            ("Matching D .pth link (optional)", self.pt_d_edit),
        )):
            field.setAccessibleName(title)
            field.textChanged.connect(self._sync_controls)
            links.addWidget(make_label(title, "muted"), 0, col)
            links.addWidget(field, 1, col)
        self.pt_btn = make_button("Download G + D", self._run_pretrained_download, "primary")
        links.addWidget(self.pt_btn, 2, 1, Qt.AlignmentFlag.AlignRight)
        pt.addWidget(self.links)
        self.pt_log = self._status_label()
        pt.addWidget(self.pt_log)
        self.pt_url_edit.textChanged.connect(self.pt_log.hide)
        self.pt_d_edit.textChanged.connect(self.pt_log.hide)
        self.catalog_btn.toggled.connect(self.pt_log.hide)
        self.catalog_btn.toggled.connect(self.catalog.setVisible)
        self.link_btn.toggled.connect(self.links.setVisible)
        self.catalog_btn.setChecked(True)
        self.links.hide()
        layout.addWidget(pairs)
        layout.addStretch()
        width = max(btn.sizeHint().width() for btn in (self.em_btn, self.pt_btn, self.rec_btn))
        for button in (self.em_btn, self.pt_btn, self.rec_btn):
            button.setMinimumWidth(width)
        self._sync_controls()

    @staticmethod
    def _picker(combo, button):
        row = QHBoxLayout()
        row.addWidget(combo, 1)
        row.addWidget(button)
        return row

    @staticmethod
    def _status_label():
        label = make_label("", "muted", word_wrap=True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.hide()
        return label

    def on_backend_ready(self, summary: dict) -> None:
        embedders = self.backend.embedder_download_choices()
        self.em_choice_combo.clear()
        self.em_choice_combo.addItems(embedders)
        self.em_choice_combo.setCurrentIndex(-1)
        self.em_choice_combo.setPlaceholderText(
            "Select an optional embedder" if embedders else "No optional embedders available"
        )
        from ilaria_pretrain_catalog import entry_for
        self._rates = {label: (entry_for(label) or {}).get("sample_rate")
                       for label in self.backend.recommended_pretrained_choices()}
        self._ready = True
        self._filter_pairs(self.rate_group.checkedId())

    def _filter_pairs(self, rate: int) -> None:
        # All rates also includes entries with missing or nonstandard metadata.
        pairs = [name for name, hz in self._rates.items() if not rate or hz == rate]
        previous = self.rec_combo.currentText()
        with QSignalBlocker(self.rec_combo):
            self.rec_combo.clear()
            self.rec_combo.addItems(pairs)
            self.rec_combo.setCurrentIndex(self.rec_combo.findText(previous))
        self.rec_combo.lineEdit().setPlaceholderText(
            "Search by name, sample rate or vocoder" if pairs else "No recommended pairs available"
        )
        self.pair_count.setText(f"{len(pairs)} pair" + ("" if len(pairs) == 1 else "s"))
        self._recommended_changed(self.rec_combo.currentText())

    def focus_download(self, embedder: str) -> None:
        """Open the requested picker without interrupting an active download."""
        if self._worker is not None:
            self.scroll.ensureWidgetVisible(self._log)
            return
        if embedder:
            target = self.em_choice_combo
            index = target.findText(embedder)
            target.setCurrentIndex(index)
        else:
            self.catalog_btn.setChecked(True)
            target = self.rec_combo
        target.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.scroll.ensureWidgetVisible(target, 0, 100)

    def _embedder_changed(self, name):
        from ilaria_hubert_assets import inference_embedder_installed

        self.em_log.hide()
        self._installed = bool(name and inference_embedder_installed(self.backend.now_dir, name))
        self._sync_controls()

    def _recommended_changed(self, label):
        self.pt_log.hide()
        valid = self._ready and self.rec_combo.findText(label) >= 0
        if valid:
            self.rec_details.set_markdown(self.backend.recommended_pretrained_info(label))
        self.rec_details.setVisible(valid)
        self._sync_controls()

    def _sync_controls(self):
        idle = self._ready and self._worker is None
        self.em_choice_combo.setEnabled(idle and self.em_choice_combo.count() > 0)
        if idle:
            self.em_btn.setText("Installed" if self._installed else "Download Embedder")
            self.pt_btn.setText("Download G + D")
            self.rec_btn.setText("Download G + D")
        self.em_btn.setEnabled(idle and self.em_choice_combo.currentIndex() >= 0 and not self._installed)
        self.rec_combo.setEnabled(idle and self.rec_combo.count() > 0)
        self.rec_btn.setEnabled(idle and self.rec_combo.findText(self.rec_combo.currentText()) >= 0)
        self.pt_btn.setEnabled(idle and bool(self.pt_url_edit.text().strip()))
        for field in (self.pt_url_edit, self.pt_d_edit, self.catalog_btn, self.link_btn):
            field.setEnabled(idle)
        for button in self.rate_group.buttons():
            button.setEnabled(idle)

    def _run_embedder_download(self):
        self._start(self.em_log, self.backend.download_embedder, self.em_choice_combo.currentText())

    def _run_recommended_download(self):
        self._start(self.pt_log, self.backend.download_recommended_pretrained, self.rec_combo.currentText())

    def _run_pretrained_download(self):
        self._start(self.pt_log, self.backend.download_pretrained,
                    self.pt_url_edit.text().strip(), self.pt_d_edit.text().strip())

    def _start(self, log, fn, *args):
        if self._worker is not None:
            return
        self._log = log
        self._log.setText("Preparing download…")
        self._log.show()
        active_button = self.em_btn if log is self.em_log else (
            self.rec_btn if self.catalog_btn.isChecked() else self.pt_btn
        )
        active_button.setText("Downloading…")
        asset = args[0] if log is self.em_log else "pretrained weights"
        self.studio.set_global_activity(f"Downloading {asset}…", 0, "Downloading")
        self._worker = GeneratorWorker(fn, *args, parent=self)
        self._sync_controls()
        self._worker.update.connect(self._log.setText)
        self._worker.progress.connect(self.studio.set_progress)
        self._worker.finished_ok.connect(self._complete)
        self._worker.failed.connect(self._failed)
        self._worker.finished.connect(self._release_worker)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.start()

    @Slot(object)
    def _complete(self, last):
        # The pretrained downloader reports failures as its last progress message.
        if not last or (self._log is self.pt_log and extract_percentage(last) != 100):
            self._failed(last or "The download stopped before installation finished.")
            return
        if self._log is self.em_log:
            self._installed = True
        self.models_changed.emit()
        self.studio.set_global_activity("Download complete. Training settings refreshed.", 100, "Ready", "badgeOk")

    @Slot(str)
    def _failed(self, message):
        self._log.setText(message)
        self.studio.set_global_activity("Download failed. Check Training Downloads.", 0, "Error", "badgeErr")

    @Slot()
    def _release_worker(self):
        self._worker = None
        self._sync_controls()


class AdvancedStuffPage(QWidget):
    """Only poll dashboard metrics while its tab is active."""

    def __init__(self, dashboard_page: QWidget, analyzer_page: QWidget, *, backend, studio, compact: bool = False, parent=None):
        super().__init__(parent)
        self.dashboard_page = dashboard_page
        self.analyzer_page = analyzer_page
        self._page_active = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.dashboard_page, "Dashboard")
        self.tabs.addTab(self.analyzer_page, "Audio Analyzer")
        self.downloads = TrainingDownloads(backend, studio, compact)
        self.tabs.addTab(self.downloads, "Training Downloads")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tabs, 1)

    def set_active(self, active: bool) -> None:
        self._page_active = bool(active)
        self.dashboard_page.set_active(self._page_active and self.tabs.currentIndex() == 0)

    def _on_tab_changed(self, idx: int) -> None:
        self.dashboard_page.set_active(self._page_active and idx == 0)

    def set_volume(self, vol: int) -> None:
        self.analyzer_page.set_volume(vol)

    def cleanup(self) -> None:
        self.dashboard_page.cleanup()
        self.analyzer_page.cleanup()
