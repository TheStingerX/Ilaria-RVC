"""Sidebar Page 3: Training Workflow, Settings, Dataset Checker, Previews & Queue."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
    QStackedWidget,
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
    DropPathLineEdit,
    FluidMarkdownPanel,
    Switch,
    configure_combo,
    make_badge,
    make_button,
    make_double_slider_row,
    make_label,
    make_scroll_tab,
    make_slider_row,
    make_subcard,
    make_switch_row,
    studio_icon,
)
from workers import CallableWorker, GeneratorWorker


class TrainingPage(QWidget):
    """Complete RVC v2 model training workspace."""

    model_name_changed = Signal(str)
    training_finished = Signal()
    downloads_requested = Signal(str)

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, initial_volume: int = 80, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._syncing_controls = False
        self._dataset_scan: dict = {}
        self._step_worker: GeneratorWorker | None = None
        self._upload_worker: GeneratorWorker | None = None
        self._check_worker: GeneratorWorker | None = None
        self._embed_inst_worker: CallableWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Top Experiment & 4-Step Workflow Bar
        wf_card = QFrame()
        wf_card.setObjectName("voiceBar")
        wf_l = QVBoxLayout(wf_card)
        wf_l.setContentsMargins(14, 10, 14, 10)
        wf_l.setSpacing(8)

        name_row = QHBoxLayout()
        name_row.addWidget(make_label("Model Name", "subsection"))
        self.model_name_edit = QLineEdit()
        self.model_name_edit.setPlaceholderText("Enter a new or existing model name")
        self.model_name_edit.textChanged.connect(self._on_model_name_changed)
        name_row.addWidget(self.model_name_edit, 1)
        self.btn_stop = make_button("Stop and Save", self.request_stop_training, "danger")
        name_row.addWidget(self.btn_stop)
        wf_l.addLayout(name_row)

        steps = QHBoxLayout()
        steps.setSpacing(8)
        self.btn_step1 = make_button("1. Process Data", self.run_preprocess, "workflow")
        self.btn_step2 = make_button("2. Feature Extraction", self.run_feature_extract, "workflow")
        self.btn_step3 = make_button("3. Train Index", self.run_train_index, "workflow")
        self.btn_step4 = make_button("4. Train Pth", self.run_train_pth, "primary")
        self._steps = (self.btn_step1, self.btn_step2, self.btn_step3, self.btn_step4)
        for button in self._steps:
            steps.addWidget(button, 1)
        wf_l.addLayout(steps)

        # Show the current step automatically and keep the other logs available.
        self.log_choice = configure_combo(QComboBox())
        self.log_choice.setAccessibleName("View training log")
        self.log_choice.setMinimumContentsLength(19)
        self.step_logs = QStackedWidget()
        self.step_logs.setFixedHeight(64 if compact else 78)
        for button in self._steps:
            log = QPlainTextEdit()
            log.setObjectName("mono")
            log.setReadOnly(True)
            log.setPlaceholderText("No messages for this step yet.")
            log.setAccessibleName(button.text() + " log")
            self.step_logs.addWidget(log)
            self.log_choice.addItem(button.text())
        self.log_choice.currentIndexChanged.connect(self.step_logs.setCurrentIndex)
        log_row = QHBoxLayout()
        log_row.addWidget(self.log_choice)
        log_row.addWidget(self.step_logs, 1)
        wf_l.addLayout(log_row)
        self.log_choice.hide()
        self.step_logs.hide()
        root.addWidget(wf_card)

        # Inner Tabs
        self.queue_timer = QTimer(self)
        self.queue_timer.setInterval(2500)
        self.queue_timer.timeout.connect(self.refresh_queue)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tabs, 1)

        self._build_settings_tab(compact)
        self._build_checker_tab(compact, initial_volume)
        self._build_previews_tab(compact, initial_volume)
        self._build_queue_tab(compact)
        self._build_notifications_tab(compact)


    def _build_redpanda(self, layout):
        card, form = make_subcard("Redpanda VC  •  22,000 Hz")
        form.addWidget(make_label(
            "RVC v2   /   HiFi-GAN NSF   /   RMVPE   /   FP32   /   100 frames per second   /   FAISS FlatL2\n"
            "Uses the Model Name above. Choose a folder with audio or one subfolder per speaker. "
            "This profile uses its own settings, with no silent files. The first run downloads missing weights.",
            "muted", word_wrap=True))
        grid = QGridLayout()
        def field(i, title, values):
            if isinstance(values, list):
                w = QComboBox()
                w.addItems(values)
            else:
                w = QSpinBox()
                w.setRange(1, values[1])
                w.setValue(values[0])
            r, c = divmod(i, 3)
            grid.addWidget(make_label(title), r*2, c)
            grid.addWidget(w, r*2+1, c)
            return w
        self.rp_embed = field(0, "Embedder", ["contentvec", "spin-v2"])
        self.rp_base = field(1, "Pretrained pair", ["From scratch", "Legacy Core 3"])
        self.rp_base.setCurrentText("Legacy Core 3")
        self._rp_contentvec_pretrained = self.rp_base.currentIndex()
        self.rp_device = field(2, "Device", ["CUDA 0", "CPU"])
        self.rp_target = field(3, "Total steps", (10000, 10000000))
        self.rp_batch = field(4, "Batch size", (1, 64))
        self.rp_every = field(5, "Save every (steps)", (1000, 10000000))
        form.addLayout(grid)
        def restrict(embed):
            if embed != "contentvec":
                self._rp_contentvec_pretrained = self.rp_base.currentIndex()
                self.rp_base.setCurrentIndex(0)
                self.rp_base.setEnabled(False)
            else:
                self.rp_base.setEnabled(True)
                self.rp_base.setCurrentIndex(self._rp_contentvec_pretrained)
        self.rp_embed.currentTextChanged.connect(restrict)
        form.addWidget(make_label("G 0.00005   /   D 0.00001   /   Full MSD + V3   /   Multi-scale mel loss\n"
            "Checkpoints stay in logs/redpanda22/logs. Resume with the same settings and a higher step target. "
            "Only the final voice and index are added to Models.", "muted", word_wrap=True))
        buttons = QHBoxLayout()
        self.rp_start = make_button("Prepare and Train", lambda: self._run_redpanda(False), "primary")
        self.rp_resume = make_button("Resume", lambda: self._run_redpanda(True))
        self.rp_install = make_button("Get Embedder", lambda: self._run_redpanda(None))
        for button in (self.rp_start, self.rp_resume, self.rp_install):
            buttons.addWidget(button)
        form.addLayout(buttons)
        self.rp_log = QPlainTextEdit()
        self.rp_log.setReadOnly(True)
        self.rp_log.setMaximumBlockCount(400)
        self.rp_log.setMinimumHeight(155)
        form.addWidget(self.rp_log)
        layout.addWidget(card)
        self.rp_card = card
        card.hide()

    def _show_rate_profile(self):
        rp = self.sr_combo.currentText() == "22k"
        self.rp_card.setVisible(rp)
        for widget in self._classic_controls:
            widget.setVisible(not rp)
        if rp:
            self._classic_logs = (not self.log_choice.isHidden(), not self.step_logs.isHidden())
            self.log_choice.hide()
            self.step_logs.hide()
        elif hasattr(self, "_classic_logs"):
            self.log_choice.setVisible(self._classic_logs[0])
            self.step_logs.setVisible(self._classic_logs[1])
            del self._classic_logs
        for i in (2, 3):
            self.tabs.setTabEnabled(i, not rp)
        return rp

    def _run_redpanda(self, resume):
        if (not self.backend.initialized or self._step_worker or self.backend.gate.is_busy()
                or (self.backend.training_queue and self.backend.training_queue.blocks_manual())):
            self.rp_log.appendPlainText("Wait for the current operation to finish.")
            return
        from ilaria_redpanda import run, get_embedder
        embed = self.rp_embed.currentText()
        if resume is None:
            action, args = get_embedder, (embed,)
        else:
            action = run
            args = (self.model_name_edit.text().strip(), self.dataset_edit.text().strip(), embed,
                    self.rp_target.value(), self.rp_batch.value(), self.rp_every.value(),
                    self.rp_device.currentText(), self.rp_base.currentIndex() == 1, resume)
        self.rp_log.clear()
        for i in range(1, self.tabs.count()):
            self.tabs.setTabEnabled(i, False)
        for button in (self.rp_start, self.rp_resume, self.rp_install):
            button.setEnabled(False)
        self.model_name_edit.setEnabled(False)
        self.sr_combo.setEnabled(False)
        self.btn_stop.setEnabled(False)
        options = {} if resume is None else dict(spawn=self.backend.gate.process, python=self.backend.python_executable)
        worker = GeneratorWorker(self.backend.gate.track(action, "Redpanda 22 kHz"), *args, parent=self, **options)
        self._step_worker = worker
        worker.update.connect(self.rp_log.appendPlainText)
        worker.failed.connect(self.rp_log.appendPlainText)
        worker.finished.connect(self._release_redpanda)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _release_redpanda(self):
        self._step_worker = None
        for i in range(self.tabs.count()):
            self.tabs.setTabEnabled(i, True)
        for button in (self.rp_start, self.rp_resume, self.rp_install):
            button.setEnabled(True)
        self.model_name_edit.setEnabled(True)
        self.sr_combo.setEnabled(True)
        self.tabs.setTabEnabled(2, False)
        self.tabs.setTabEnabled(3, False)
        self.btn_stop.setEnabled(True)



    def _build_settings_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        # Dataset Card
        ds_card, ds_l = make_subcard("Dataset")
        ds_row = QHBoxLayout()
        ds_row.addWidget(make_label("Path to Dataset:", "muted"))
        self.dataset_edit = DropPathLineEdit("datasets")
        self.dataset_edit.setText("datasets")
        ds_row.addWidget(self.dataset_edit, 1)
        ds_row.addWidget(make_button("Browse…", self._browse_dataset))
        ds_row.addWidget(make_button("Open", self._open_dataset))
        ds_l.addLayout(ds_row)

        imp_row = QHBoxLayout()
        self.import_ds_btn = make_button("Import Audio / ZIP into datasets…", self._import_dataset_files)
        self.import_ds_log = make_label("Original recordings are copied safely into datasets/.", "muted", word_wrap=True)
        imp_row.addWidget(self.import_ds_btn)
        imp_row.addWidget(self.import_ds_log, 1)
        ds_l.addLayout(imp_row)

        mng_row = QHBoxLayout()
        mng_row.addWidget(make_label("Manage datasets:", "muted"))
        self.remove_ds_combo = configure_combo(QComboBox())
        mng_row.addWidget(self.remove_ds_combo, 1)
        mng_row.addWidget(make_button("Refresh", self.refresh_datasets))
        mng_row.addWidget(make_button("Delete Selected", self._delete_dataset, "danger"))
        ds_l.addLayout(mng_row)
        lay.addWidget(ds_card)

        # Architecture & Embedder Card
        arch_card, arch_l = make_subcard("Model Architecture & Embedder")
        a_grid = QGridLayout()
        a_grid.setHorizontalSpacing(10)
        a_grid.setVerticalSpacing(6)
        rate_card, rate_layout = make_subcard("Sample Rate")
        lay.addWidget(rate_card)
        a_grid.addWidget(make_label("Vocoder", "muted"), 0, 1)
        a_grid.addWidget(make_label("Index Algorithm", "muted"), 0, 2)

        self.sr_combo = configure_combo(QComboBox())
        self.sr_combo.addItems(["32k", "40k", "44.1k", "48k", "22k"])
        self.sr_combo.setToolTip("22 kHz activates Redpanda. 44.1 kHz uses RefineGAN with Pitch Guidance.")
        self.vocoder_combo = configure_combo(QComboBox())
        self.vocoder_combo.addItems(["HiFi-GAN", "MRF HiFi-GAN", "RefineGAN"])
        self.index_algo_combo = configure_combo(QComboBox())
        self.index_algo_combo.addItems(["Auto", "Faiss", "KMeans"])
        rate_layout.addWidget(self.sr_combo)
        self._build_redpanda(lay)
        a_grid.addWidget(self.vocoder_combo, 1, 1)
        a_grid.addWidget(self.index_algo_combo, 1, 2)
        arch_l.addLayout(a_grid)

        pg_row, self.pitch_guidance_sw = make_switch_row(
            "Pitch Guidance (F0)", "Keep enabled for normal singing and expressive speech models", checked=True
        )
        arch_l.addWidget(pg_row)

        emb_row = QHBoxLayout()
        emb_row.addWidget(make_label("Embedder Model:", "muted"))
        self.embedder_combo = configure_combo(QComboBox())
        self.embedder_combo.addItem("contentvec")
        emb_row.addWidget(self.embedder_combo, 1)
        emb_row.addWidget(make_button("Refresh", self.refresh_downloaded_weights))
        self.get_embedder_btn = make_button(
            "Embedders", lambda: self.downloads_requested.emit(self.embedder_combo.currentText()),
            tooltip="Open embedder downloads in Advanced Stuff",
        )
        self.get_embedder_btn.setIcon(studio_icon("download", 16))
        emb_row.addWidget(self.get_embedder_btn)
        arch_l.addLayout(emb_row)
        self.embedder_avail_lbl = make_label("ContentVec is included.", "muted", word_wrap=True)
        arch_l.addWidget(self.embedder_avail_lbl)

        cust_emb = CollapsibleSection("Custom Embedder Upload (RVC v2)", expanded=False)
        ce_l = cust_emb.content_layout()
        self.ce_folder_edit = QLineEdit()
        self.ce_folder_edit.setPlaceholderText("Folder Name")
        ce_l.addWidget(self.ce_folder_edit)
        r1 = QHBoxLayout()
        self.ce_bin_edit = DropPathLineEdit("Upload .bin")
        r1.addWidget(self.ce_bin_edit, 1)
        r1.addWidget(make_button("Browse .bin…", lambda: self._pick_file(self.ce_bin_edit, "PyTorch (*.bin)")))
        ce_l.addLayout(r1)
        r2 = QHBoxLayout()
        self.ce_json_edit = DropPathLineEdit("Upload config.json")
        r2.addWidget(self.ce_json_edit, 1)
        r2.addWidget(make_button("Browse .json…", lambda: self._pick_file(self.ce_json_edit, "JSON (*.json)")))
        ce_l.addLayout(r2)
        r3 = QHBoxLayout()
        self.ce_save_btn = make_button("Save Custom Embedder", self._save_custom_embedder, "primary")
        self.ce_status_lbl = make_label("", "muted", word_wrap=True)
        r3.addWidget(self.ce_save_btn)
        r3.addWidget(self.ce_status_lbl, 1)
        ce_l.addLayout(r3)
        arch_l.addWidget(cust_emb)

        sil_w, self.silent_slider, _ = make_slider_row("Silent training files", 0, 10, 2, step=1)
        arch_l.addWidget(sil_w)
        lay.addWidget(arch_card)

        # Training Parameters Card
        prm_card, prm_l = make_subcard("Training Parameters & Pitch Extraction")
        p_grid = QGridLayout()
        p_grid.setHorizontalSpacing(10)
        p_grid.setVerticalSpacing(6)
        p_grid.addWidget(make_label("Training Target", "muted"), 0, 0)
        p_grid.addWidget(make_label("Pitch Extraction Algorithm", "muted"), 0, 1)
        p_grid.addWidget(make_label("Speaker ID", "muted"), 0, 2)

        self.target_combo = configure_combo(QComboBox())
        self.target_combo.addItems(["Epochs", "Steps"])
        self.f0_method_combo = configure_combo(QComboBox())
        self.f0_method_combo.addItems(["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "dio", "rmvpe_gpu"])
        self.speaker_spin = QSpinBox()
        self.speaker_spin.setRange(0, 4)
        p_grid.addWidget(self.target_combo, 1, 0)
        p_grid.addWidget(self.f0_method_combo, 1, 1)
        p_grid.addWidget(self.speaker_spin, 1, 2)
        prm_l.addLayout(p_grid)

        self.rmvpe_gpu_row = QWidget()
        self.rmvpe_gpu_row.setObjectName("transparent")
        rg_l = QHBoxLayout(self.rmvpe_gpu_row)
        rg_l.setContentsMargins(0, 0, 0, 0)
        rg_l.addWidget(make_label("RMVPE GPU processes (e.g. 0-0):", "muted"))
        self.gpus_rmvpe_edit = QLineEdit("0-0")
        rg_l.addWidget(self.gpus_rmvpe_edit, 1)
        self.rmvpe_gpu_row.setVisible(False)
        prm_l.addWidget(self.rmvpe_gpu_row)

        self.epochs_w, self.epochs_slider, _ = make_slider_row("Total Epochs", 2, 1000, 300, step=1)
        prm_l.addWidget(self.epochs_w)

        self.steps_row = QWidget()
        self.steps_row.setObjectName("transparent")
        st_l = QHBoxLayout(self.steps_row)
        st_l.setContentsMargins(0, 0, 0, 0)
        st_l.addWidget(make_label("Total Steps:", "muted"))
        self.total_steps_spin = QSpinBox()
        self.total_steps_spin.setRange(1, 1000000)
        self.total_steps_spin.setValue(10000)
        self.total_steps_spin.setSingleStep(500)
        st_l.addWidget(self.total_steps_spin)
        st_l.addStretch()
        self.steps_row.setVisible(False)
        prm_l.addWidget(self.steps_row)
        self.ema_row, self.ema_switch = make_switch_row(
            "EMA (Experimental)", "Average generator weights for previews and model exports.", checked=False
        )
        self.ema_row.hide()
        prm_l.addWidget(self.ema_row)

        save_w, self.save_freq_slider, _ = make_slider_row("Save frequency (epochs)", 1, 1000, 100, step=1)
        bs_w, self.batch_slider, _ = make_slider_row("Batch Size (per GPU)", 1, 64, 8, step=1)
        cpu_w, self.cpu_slider, _ = make_slider_row("CPU Threads (data preparation)", 1, 12, 8, step=1)
        prm_l.addWidget(save_w)
        prm_l.addWidget(bs_w)
        prm_l.addWidget(cpu_w)

        r_sl, self.save_latest_sw = make_switch_row(
            "Save last ckpt as final Model", "Overwrite G_2333333.pth / D_2333333.pth instead of keeping every interval", checked=True
        )
        r_cg, self.cache_gpu_sw = make_switch_row(
            "Cache data to GPU", "Speeds up small datasets if VRAM permits (must be off for Steps mode)", checked=False
        )
        r_ew, self.save_every_sw = make_switch_row(
            "Create model at save frequency", "Also export an inference .pth at every save interval", checked=False
        )
        prm_l.addWidget(r_sl)
        prm_l.addWidget(r_cg)
        prm_l.addWidget(r_ew)
        lay.addWidget(prm_card)

        # Precision & Pretrained Card
        pp_card, pp_l = make_subcard("Precision & Pretrained Weights (G + D)")
        pr_row = QHBoxLayout()
        pr_row.addWidget(make_label("Training Precision:", "muted"))
        self.precision_combo = configure_combo(QComboBox())
        self.precision_combo.addItem("Automatic", "FP32")
        pr_row.addWidget(self.precision_combo)
        self.precision_status_lbl = make_label("", "muted", word_wrap=True)
        pr_row.addWidget(self.precision_status_lbl, 1)
        pp_l.addLayout(pr_row)

        pt_row = QHBoxLayout()
        pt_row.addWidget(make_label("Pretrained (G + D):", "muted"))
        self.pretrain_combo = configure_combo(QComboBox())
        pt_row.addWidget(self.pretrain_combo, 1)
        pt_row.addWidget(make_button("Refresh", self._sync_training_controls))
        self.get_pair_btn = make_button(
            "Pretrained pairs", lambda: self.downloads_requested.emit(""),
            tooltip="Open pretrained downloads in Advanced Stuff",
        )
        self.get_pair_btn.setIcon(studio_icon("download", 16))
        pt_row.addWidget(self.get_pair_btn)
        pp_l.addLayout(pt_row)
        self.pretrain_g = ""
        self.pretrain_d = ""
        self.pretrain_log_lbl = make_label("", "muted", word_wrap=True)
        pp_l.addWidget(self.pretrain_log_lbl)
        lay.addWidget(pp_card)

        # Hardware GPUs Card
        gpu_card, gpu_l = make_subcard("GPU Selection")
        g_grid = QGridLayout()
        g_grid.setHorizontalSpacing(10)
        g_grid.setVerticalSpacing(6)
        g_grid.addWidget(make_label("Feature Extraction GPU IDs (e.g. 0-2)", "muted"), 0, 0)
        g_grid.addWidget(make_label("Training GPU IDs (e.g. 0-1)", "muted"), 0, 1)
        self.gpus6_edit = QLineEdit("0")
        self.gpus16_edit = QLineEdit("0")
        g_grid.addWidget(self.gpus6_edit, 1, 0)
        g_grid.addWidget(self.gpus16_edit, 1, 1)
        gpu_l.addLayout(g_grid)
        self.gpu_info_lbl = make_label("Detecting GPUs…", "muted", word_wrap=True)
        gpu_l.addWidget(make_label("GPUs available for training", "strong"))
        gpu_l.addWidget(self.gpu_info_lbl)
        self.gpu_devices_layout = QVBoxLayout()
        self.gpu_devices_layout.setSpacing(6)
        gpu_l.addLayout(self.gpu_devices_layout)
        lay.addWidget(gpu_card)

        self._classic_controls = (*self._steps, self.btn_stop, arch_card, prm_card, pp_card, gpu_card)
        # Wire reactive control sync
        self.sr_combo.currentIndexChanged.connect(self._on_sample_rate_changed)
        self.vocoder_combo.currentIndexChanged.connect(self._on_vocoder_changed)
        for cb in (self.embedder_combo, self.target_combo, self.f0_method_combo, self.pretrain_combo):
            cb.currentIndexChanged.connect(self._sync_training_controls)
        self.pitch_guidance_sw.toggled.connect(self._sync_training_controls)
        self.cache_gpu_sw.toggled.connect(self._sync_training_controls)

        self.precision_combo.currentIndexChanged.connect(lambda _: self._sync_precision(store=True))
        self.gpus16_edit.textChanged.connect(lambda _: self._sync_precision(store=False))

        lay.addStretch()
        self.tabs.addTab(scroll, "Workflow && Settings")

    def _build_checker_tab(self, compact: bool, initial_volume: int) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        cfg_card, cfg_l = make_subcard("Dataset Checker")
        cfg_l.addWidget(
            make_label(
                "Scans audio files directly inside Path to Dataset without modifying source recordings.",
                "muted",
                word_wrap=True,
            )
        )
        sw1, self.chk_silence_slider, _ = make_slider_row("Silence threshold (dBFS)", -70, -20, -45, step=1, suffix=" dBFS")
        sw2, _, self.chk_sec_spin = make_double_slider_row("Flag silences longer than (s)", 0.5, 10.0, 2.0, step=0.5, decimals=1, suffix=" s")
        sw3, self.chk_vol_slider, _ = make_slider_row("Volume difference warning (dB)", 3, 18, 6, step=1, suffix=" dB")
        cfg_l.addWidget(sw1)
        cfg_l.addWidget(sw2)
        cfg_l.addWidget(sw3)

        btn_row = QHBoxLayout()
        self.chk_btn = make_button("Check Dataset", self.run_dataset_check, "primary")
        self.chk_log_lbl = make_label("", "muted", word_wrap=True)
        btn_row.addWidget(self.chk_btn)
        btn_row.addWidget(self.chk_log_lbl, 1)
        cfg_l.addLayout(btn_row)
        lay.addWidget(cfg_card)

        rep_card, rep_l = make_subcard("Check Report")
        self.chk_report_view = FluidMarkdownPanel(
            "Click Check Dataset above to scan recording levels, silences, and potential clipping."
        )
        rep_l.addWidget(self.chk_report_view)
        lay.addWidget(rep_card)

        prev_card, prev_l = make_subcard("Recording Preview (12s)")
        pr_row = QHBoxLayout()
        self.chk_rec_combo = configure_combo(QComboBox())
        pr_row.addWidget(self.chk_rec_combo, 1)
        pr_row.addWidget(make_label("Start (s):", "muted"))
        self.chk_offset_spin = QSpinBox()
        self.chk_offset_spin.setRange(0, 36000)
        pr_row.addWidget(self.chk_offset_spin)
        prev_l.addLayout(pr_row)

        gap_row, self.chk_gap_sw = make_switch_row("Start just before longest silence", "", checked=True)
        prev_l.addWidget(gap_row)

        load_row = QHBoxLayout()
        load_row.addWidget(make_button("Load 12-Second Preview", self._load_checker_preview, "primary"))
        self.chk_prev_status = make_label("", "muted", word_wrap=True)
        load_row.addWidget(self.chk_prev_status, 1)
        prev_l.addLayout(load_row)

        self.chk_player = WaveformAudioPlayer("Dataset Recording Preview", initial_volume=initial_volume)
        prev_l.addWidget(self.chk_player)
        lay.addWidget(prev_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Dataset Checker")

    def _build_previews_tab(self, compact: bool, initial_volume: int) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        prev_card, prev_l = make_subcard("Training Previews")
        en_row, self.preview_enabled_sw = make_switch_row(
            "Generate training previews",
            "Convert a <=30s test recording on CPU at every N epochs (Index Ratio 0)",
            checked=False,
        )
        self.preview_enabled_sw.toggled.connect(self._sync_training_controls)
        prev_l.addWidget(en_row)

        self.prev_controls_box = QWidget()
        self.prev_controls_box.setObjectName("transparent")
        pc_l = QVBoxLayout(self.prev_controls_box)
        pc_l.setContentsMargins(0, 0, 0, 0)
        pc_l.setSpacing(6)

        src_row = QHBoxLayout()
        src_row.addWidget(make_label("Preview source (<=30s):", "muted"))
        self.prev_src_edit = DropPathLineEdit("Upload or drop a short test audio clip")
        src_row.addWidget(self.prev_src_edit, 1)
        src_row.addWidget(make_button("Browse…", lambda: self._pick_file(self.prev_src_edit, "Audio (*.wav *.mp3 *.flac *.ogg *.m4a)")))
        pc_l.addLayout(src_row)

        ev_w, self.prev_every_slider, _ = make_slider_row("Preview every N epochs", 1, 100, 10, step=1)
        pi_w, self.prev_pitch_slider, _ = make_slider_row("Preview Pitch (semitones)", -24, 24, 0, step=1)
        pc_l.addWidget(ev_w)
        pc_l.addWidget(pi_w)

        pm_row = QHBoxLayout()
        pm_row.addWidget(make_label("Preview Pitch Extraction:", "muted"))
        self.prev_method_combo = configure_combo(QComboBox())
        self.prev_method_combo.addItems(["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "crepe"])
        pm_row.addWidget(self.prev_method_combo, 1)
        pc_l.addLayout(pm_row)
        self.prev_controls_box.setVisible(False)
        prev_l.addWidget(self.prev_controls_box)

        hist_row = QHBoxLayout()
        hist_row.addWidget(make_label("Saved preview epoch:", "muted"))
        self.prev_history_combo = configure_combo(QComboBox())
        self.prev_history_combo.currentTextChanged.connect(self._on_preview_selected)
        hist_row.addWidget(self.prev_history_combo, 1)
        hist_row.addWidget(make_button("Refresh Previews", self.refresh_training_previews))
        prev_l.addLayout(hist_row)

        self.prev_log_lbl = make_label("Training previews are optional. Enable above before starting training.", "muted", word_wrap=True)
        prev_l.addWidget(self.prev_log_lbl)

        self.prev_player = WaveformAudioPlayer("Training Preview Audio", initial_volume=initial_volume)
        prev_l.addWidget(self.prev_player)
        lay.addWidget(prev_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Previews")

    def _build_notifications_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)
        al_card, al_l = make_subcard("Windows Training Notifications")
        d_row, self.notif_desktop_sw = make_switch_row("Desktop alerts (completion or error)", "", checked=True)
        s_row, self.notif_sound_sw = make_switch_row("Sound alerts (completion or error)", "", checked=True)
        al_l.addWidget(d_row)
        al_l.addWidget(s_row)

        t_row = QHBoxLayout()
        t_row.addWidget(make_button("Test Alerts", self._test_alerts))
        self.notif_status_lbl = make_label("Click Test Alerts to verify Windows notifications.", "muted", word_wrap=True)
        t_row.addWidget(self.notif_status_lbl, 1)
        al_l.addLayout(t_row)
        lay.addWidget(al_card)
        lay.addStretch()
        self.tabs.addTab(scroll, "Notifications")

    def _build_queue_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        q_card, q_l = make_subcard("Sequential Training Queue")
        auto_row, self.queue_auto_prepare_sw = make_switch_row(
            "Automatically run Process Data, Feature Extraction and Train Index for this job",
            "Saves a separate snapshot of dataset & settings so queued jobs remain isolated",
            checked=True,
        )
        q_l.addWidget(auto_row)

        bar1 = QHBoxLayout()
        bar1.addWidget(make_button("Add Current Settings to Queue", self.add_to_queue, "primary"))
        bar1.addWidget(make_button("Start Queue", self.start_queue, "primary"))
        bar1.addWidget(make_button("Pause After Current", self.pause_queue))
        bar1.addWidget(make_button("Refresh Queue", self.refresh_queue))
        q_l.addLayout(bar1)

        self.queue_action_lbl = make_label("", "muted", word_wrap=True)
        q_l.addWidget(self.queue_action_lbl)

        self.queue_table = QTableWidget(0, 6)
        self.queue_table.setHorizontalHeaderLabels(["#", "Model", "Status", "Target", "Batch", "Precision"])
        self.queue_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.queue_table.setMinimumHeight(140)
        q_l.addWidget(self.queue_table)

        bar2 = QHBoxLayout()
        bar2.addWidget(make_label("Job:", "muted"))
        self.queue_job_combo = configure_combo(QComboBox())
        bar2.addWidget(self.queue_job_combo, 1)
        bar2.addWidget(make_button("Retry Selected", self.retry_queue_job))
        bar2.addWidget(make_button("Remove Selected", self.remove_queue_job, "danger"))
        q_l.addLayout(bar2)

        self.queue_log_box = QPlainTextEdit()
        self.queue_log_box.setObjectName("mono")
        self.queue_log_box.setReadOnly(True)
        self.queue_log_box.setMinimumHeight(90)
        self.queue_log_box.setMaximumHeight(140)
        q_l.addWidget(self.queue_log_box)
        lay.addWidget(q_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Training Queue")

    def _show_training_gpus(self, info: str) -> None:
        while self.gpu_devices_layout.count():
            self.gpu_devices_layout.takeAt(0).widget().deleteLater()

        for line in info.splitlines():
            gpu_id, separator, name = line.partition("\t")
            if not (separator and gpu_id.isdecimal() and name.strip()):
                continue
            card = QFrame()
            card.setObjectName("trainingGpu")
            row = QHBoxLayout(card)
            row.setContentsMargins(10, 7, 10, 7)
            row.setSpacing(10)
            row.addWidget(make_badge(f"GPU {gpu_id}"))
            row.addWidget(make_label(name.strip(), "strong", word_wrap=True), 1)
            self.gpu_devices_layout.addWidget(card)

        has_devices = self.gpu_devices_layout.count() > 0
        self.gpu_info_lbl.setText("" if has_devices else "No supported GPU detected for training.")
        self.gpu_info_lbl.setVisible(not has_devices)

    def on_backend_ready(self, summary: dict) -> None:
        self._syncing_controls = True
        try:
            self.gpus6_edit.setText(summary.get("gpus", ""))
            self.gpus16_edit.setText(summary.get("gpus", ""))
            self._show_training_gpus(summary.get("gpu_info", ""))
            self.precision_combo.clear()
            self.precision_combo.addItem("Automatic", summary.get("precision", "FP32"))
            for precision in summary.get("precisions", ["FP32"]):
                self.precision_combo.addItem(precision, precision)
            if summary.get("precision_manual"):
                self.precision_combo.setCurrentText(summary.get("precision", "FP32"))

            methods = self.backend.pitch_methods_training()
            self.f0_method_combo.clear()
            self.f0_method_combo.addItems(methods)
            if "rmvpe" in methods:
                self.f0_method_combo.setCurrentText("rmvpe")

            self.refresh_datasets(summary.get("datasets"))
        finally:
            self._syncing_controls = False

        self._sync_training_controls()
        self._sync_precision(store=False)
        self._on_tab_changed(self.tabs.currentIndex())

    def showEvent(self, event):
        super().showEvent(event)
        self._on_tab_changed(self.tabs.currentIndex())

    def hideEvent(self, event):
        self.queue_timer.stop()
        super().hideEvent(event)

    def _on_tab_changed(self, idx: int) -> None:
        if idx == 3 and self.isVisible() and self.backend.initialized:
            self.refresh_queue()
            self.queue_timer.start()
        else:
            self.queue_timer.stop()

    def _on_model_name_changed(self, text: str) -> None:
        self._sync_precision(store=False)
        self.model_name_changed.emit(text.strip())

    def refresh_datasets(self, datasets=None) -> None:
        if not self.backend.initialized:
            return
        items = datasets if isinstance(datasets, (list, tuple)) else self.backend.list_datasets()
        cur = self.remove_ds_combo.currentText()
        self.remove_ds_combo.clear()
        self.remove_ds_combo.addItems(items)
        if cur in items:
            self.remove_ds_combo.setCurrentText(cur)

    def refresh_downloaded_weights(self) -> None:
        self._sync_training_controls()

    def _update_embedder_availability(self, *_args) -> None:
        if self._syncing_controls or not self.backend.initialized:
            return
        self.embedder_avail_lbl.setText(self._download_hint(
            self.backend.describe_training_embedder(self.embedder_combo.currentText())
        ))

    @staticmethod
    def _download_hint(text):
        return str(text).replace("Other → Download embedders", "Advanced Stuff → Training Downloads")

    def _apply_combo_update(self, combo: QComboBox, upd: dict) -> None:
        if "choices" in upd:
            choices = [str(c) for c in upd["choices"]]
            cur = combo.currentText()
            with QSignalBlocker(combo):
                if choices != [combo.itemText(i) for i in range(combo.count())]:
                    combo.clear()
                    combo.addItems(choices)
                target = str(upd.get("value", cur))
                combo.setCurrentText(target if target in choices else cur)
        elif "value" in upd and combo.findText(str(upd["value"])) >= 0:
            combo.setCurrentText(str(upd["value"]))
        if "interactive" in upd:
            combo.setEnabled(bool(upd["interactive"]))
        if "visible" in upd:
            combo.setVisible(bool(upd["visible"]))

    def _on_sample_rate_changed(self, *_args) -> None:
        if self._syncing_controls or self._show_rate_profile():
            return
        if self._syncing_controls or not self.backend.initialized:
            return
        rate = self.sr_combo.currentText()
        vocoder = self.vocoder_combo.currentText()
        if rate == "44.1k":
            vocoder = "RefineGAN"
        elif rate == "48k" and vocoder == "RefineGAN":
            vocoder = "HiFi-GAN"

        self._syncing_controls = True
        try:
            if vocoder == "RefineGAN":
                self.pitch_guidance_sw.setChecked(True)
                if self.vocoder_combo.findText(vocoder) < 0:
                    self.vocoder_combo.addItem(vocoder)
            self.vocoder_combo.setCurrentText(vocoder)
        finally:
            self._syncing_controls = False
        self._sync_training_controls()

    def _on_vocoder_changed(self, *_args) -> None:
        if self._syncing_controls or not self.backend.initialized:
            return
        vocoder = self.vocoder_combo.currentText()
        rate = self.sr_combo.currentText()
        self._syncing_controls = True
        try:
            if vocoder == "RefineGAN" and rate == "48k":
                self.sr_combo.setCurrentText("44.1k")
            elif vocoder != "RefineGAN" and rate == "44.1k":
                self.sr_combo.setCurrentText("48k")
        finally:
            self._syncing_controls = False
        self._sync_training_controls()

    def _sync_training_controls(self, *_args) -> None:
        if self.sr_combo.currentText() == "22k":
            return
        if self._syncing_controls or not self.backend.initialized:
            return
        self._syncing_controls = True
        try:
            res = self.backend.update_training_controls(
                vocoder=self.vocoder_combo.currentText(),
                rate=self.sr_combo.currentText(),
                pitch=self.pitch_guidance_sw.isChecked(),
                embedder=self.embedder_combo.currentText(),
                target=self.target_combo.currentText(),
                cache=self.cache_gpu_sw.isChecked(),
                precision=self.precision_combo.currentData(),
                pretrain=self.pretrain_combo.currentText() or "Auto (official pretrained for current settings)",
                generator=self.pretrain_g,
                discriminator=self.pretrain_d,
                method=self.f0_method_combo.currentText(),
                preview=self.preview_enabled_sw.isChecked(),
            )
            rate_update = {**res["rate"], "choices": ["32k", "40k", "44.1k", "48k", "22k"]}
            self._apply_combo_update(self.sr_combo, rate_update)
            if "value" in res["pitch"]:
                self.pitch_guidance_sw.setChecked(bool(res["pitch"]["value"]))
            if "interactive" in res["pitch"]:
                self.pitch_guidance_sw.setEnabled(bool(res["pitch"]["interactive"]))
            self._apply_combo_update(self.vocoder_combo, res["vocoder"])
            self._apply_combo_update(self.embedder_combo, res["embedder"])

            cache_upd = res["cache"]
            if "value" in cache_upd:
                self.cache_gpu_sw.setChecked(cache_upd["value"] in (True, "Yes", "是"))
            if "interactive" in cache_upd:
                self.cache_gpu_sw.setEnabled(bool(cache_upd["interactive"]))

            from ilaria_pretrain_selector import AUTO

            pretrain_update = res["pretrain"]
            choices = pretrain_update.get("choices", [])
            if AUTO in choices:
                # Auto already resolves the official pair for the current training settings.
                pretrain_update = {
                    **pretrain_update,
                    "choices": [choice for choice in choices if not choice.startswith("Original RVC ")],
                }
            self._apply_combo_update(self.pretrain_combo, pretrain_update)
            self.pretrain_g = res["generator"]
            self.pretrain_d = res["discriminator"]
            self.pretrain_log_lbl.setText(res["pretrain_status"].replace(
                "Download pretrained pairs in Other, then refresh this list.",
                "Find pairs in Advanced Stuff → Training Downloads.",
            ))
            self._apply_combo_update(self.f0_method_combo, res["method"])
            self.rmvpe_gpu_row.setVisible(bool(res["gpus_rmvpe"].get("visible", False)))
            self.gpus_rmvpe_edit.setEnabled(bool(res["gpus_rmvpe"].get("interactive", True)))
            self.epochs_w.setVisible(res["epochs_visible"])
            self.steps_row.setVisible(res["steps_visible"])
            self.ema_row.setVisible(res["steps_visible"])
            self.prev_controls_box.setVisible(res["preview_controls_visible"])
            self.gpus6_edit.setEnabled(res["cuda_interactive"])
            self.gpus16_edit.setEnabled(res["cuda_interactive"])
        finally:
            self._syncing_controls = False
        self._update_embedder_availability()

    def _sync_precision(self, store: bool = False) -> None:
        if self._syncing_controls or not self.backend.initialized:
            return
        self._syncing_controls = True
        try:
            fn = self.backend.store_precision_selection if store else self.backend.update_precision_selector
            automatic = self.precision_combo.currentText() == "Automatic"
            choices, value, _, status = fn(
                self.gpus16_edit.text().strip(),
                self.model_name_edit.text().strip(),
                automatic,
                self.precision_combo.currentData(),
                not automatic,
            )
            self.precision_combo.clear()
            self.precision_combo.addItem("Automatic", value if automatic else "FP32")
            for precision in choices:
                self.precision_combo.addItem(precision, precision)
            if not automatic:
                self.precision_combo.setCurrentText(value)
            status = status.replace("(Automatic)", "(Automatic, based on selected GPUs)")
            self.precision_status_lbl.setText(status)
        except Exception as exc:
            self.precision_status_lbl.setText(str(exc))
        finally:
            self._syncing_controls = False

    def _show_step_log(self, step: int):
        self.log_choice.setCurrentIndex(step - 1)
        self.log_choice.show()
        self.step_logs.show()
        return self.step_logs.widget(step - 1)

    def _set_workflow_busy(self, step: int = 0) -> None:
        for index, button in enumerate(self._steps, 1):
            button.setEnabled(not step)
            button.setProperty("running", step == index)
            button.style().unpolish(button)
            button.style().polish(button)
        self.sr_combo.setEnabled(not step)
        self.btn_stop.setEnabled(step in (0, 4))
        if step:
            self._show_step_log(step).setPlainText("Starting…")

    def _start_step(self, step: int) -> None:
        self._active_step = step
        self._set_workflow_busy(step)
        worker = self._step_worker
        worker.update.connect(self._update_step)
        worker.progress.connect(self.studio.set_progress)
        worker.finished_ok.connect(self._finish_step)
        worker.failed.connect(self._step_error)
        worker.finished.connect(self._release_step)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _release_step(self):
        self._step_worker = None
        self._set_workflow_busy()

    def _step_error(self, message):
        text = self._download_hint(message or "The operation ended without a result.")
        self._show_step_log(self._active_step).setPlainText(text)
        self.studio.set_global_activity(text.splitlines()[0], 0, "Error", tone="badgeErr")

    def _finish_step(self, last):
        # The training generators report validation failures as a final log entry.
        text = self._download_hint((last[0] if isinstance(last, tuple) and last else last) or "")
        step = self._active_step
        saved = step == 4 and text.startswith("STOPPED! Training saved")
        confirmed = ("Pre-Process done!", "Feature Extraction done!", "Train Index done!",
                     "DONE! Training completed")
        complete = text.startswith(confirmed[step - 1])
        if not (complete or saved):
            self._step_error(text)
            return
        if step >= 3:
            self.training_finished.emit()
        badge = "Saved" if saved else f"Step {step} done"
        self.studio.set_global_activity(text.splitlines()[0], 0 if saved else 100, badge, tone="badgeOk")

    def _update_step(self, item):
        if self._active_step != 4:
            self.step_logs.widget(self._active_step - 1).setPlainText(self._download_hint(item))
            return
        text, p_status, p_audio, p_choices = item
        self.step_logs.widget(3).setPlainText(self._download_hint(text))
        if p_status:
            self.prev_log_lbl.setText(p_status)
        if p_choices is not None and list(p_choices) != [
            self.prev_history_combo.itemText(i) for i in range(self.prev_history_combo.count())
        ]:
            cur = self.prev_history_combo.currentText()
            self.prev_history_combo.blockSignals(True)
            self.prev_history_combo.clear()
            self.prev_history_combo.addItems(p_choices)
            if cur in p_choices:
                self.prev_history_combo.setCurrentText(cur)
            elif p_choices:
                self.prev_history_combo.setCurrentIndex(len(p_choices) - 1)
            self.prev_history_combo.blockSignals(False)
        if p_audio:
            self.prev_player.set_audio_path(p_audio, Path(p_audio).name)

    def run_preprocess(self) -> None:
        if not self.backend.initialized or self._step_worker is not None:
            return
        self.studio.set_global_activity("Preprocessing dataset…", 0, "Step 1/4")
        self._step_worker = GeneratorWorker(
            self.backend.preprocess_dataset,
            self.dataset_edit.text().strip(),
            self.model_name_edit.text().strip(),
            self.sr_combo.currentText(),
            self.cpu_slider.value(),
            parent=self,
        )
        self._start_step(1)

    def run_feature_extract(self) -> None:
        if not self.backend.initialized or self._step_worker is not None:
            return
        self.studio.set_global_activity("Extracting pitch & audio features…", 0, "Step 2/4")
        self._step_worker = GeneratorWorker(
            self.backend.extract_f0_feature,
            self.gpus6_edit.text().strip(),
            self.cpu_slider.value(),
            self.f0_method_combo.currentText(),
            self.pitch_guidance_sw.isChecked(),
            self.model_name_edit.text().strip(),
            "v2",
            self.gpus_rmvpe_edit.text().strip(),
            self.precision_combo.currentData(),
            self.dataset_edit.text().strip(),
            self.embedder_combo.currentText(),
            parent=self,
        )
        self._start_step(2)

    def run_train_index(self) -> None:
        if not self.backend.initialized or self._step_worker is not None:
            return
        self.studio.set_global_activity("Training FAISS retrieval index…", 0, "Step 3/4")
        self._step_worker = GeneratorWorker(
            self.backend.train_index,
            self.model_name_edit.text().strip(),
            "v2",
            self.dataset_edit.text().strip(),
            self.index_algo_combo.currentText(),
            parent=self,
        )
        self._start_step(3)

    def run_train_pth(self) -> None:
        if not self.backend.initialized or self._step_worker is not None:
            return
        self.studio.set_global_activity("Training neural voice model…", 0, "Step 4/4")
        self._step_worker = GeneratorWorker(
            self.backend.train_pth,
            self.model_name_edit.text().strip(),
            self.sr_combo.currentText(),
            self.pitch_guidance_sw.isChecked(),
            self.speaker_spin.value(),
            self.save_freq_slider.value(),
            self.epochs_slider.value(),
            self.batch_slider.value(),
            self.save_latest_sw.isChecked(),
            self.pretrain_g,
            self.pretrain_d,
            self.gpus16_edit.text().strip(),
            self.cache_gpu_sw.isChecked(),
            self.save_every_sw.isChecked(),
            "v2",
            self.precision_combo.currentData(),
            self.preview_enabled_sw.isChecked(),
            self.prev_src_edit.text().strip() or None,
            self.prev_every_slider.value(),
            self.prev_pitch_slider.value(),
            self.prev_method_combo.currentText(),
            self.notif_desktop_sw.isChecked(),
            self.notif_sound_sw.isChecked(),
            self.dataset_edit.text().strip(),
            self.vocoder_combo.currentText(),
            self.embedder_combo.currentText(),
            self.silent_slider.value(),
            self.target_combo.currentText(),
            self.total_steps_spin.value(),
            self.index_algo_combo.currentText(),
            self.pretrain_combo.currentText(),
            (self.precision_combo.currentText() == "Automatic"),
            (self.precision_combo.currentText() != "Automatic"),
            generator_ema=self.ema_switch.isChecked(),
            parent=self,
        )
        self._start_step(4)

    def request_stop_training(self) -> None:
        if not self.backend.initialized:
            return
        msg = self.backend.stop_and_save_training()
        self._show_step_log(4).appendPlainText(msg)

    def _browse_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder", str(self.backend.app_root))
        if folder:
            self.dataset_edit.setText(folder)

    def _open_dataset(self) -> None:
        raw = self.dataset_edit.text().strip() or "datasets"
        p = Path(raw)
        if not p.is_absolute():
            p = self.backend.app_root / p
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(p.resolve())])

    def _import_dataset_files(self) -> None:
        if self._upload_worker and self._upload_worker.isRunning():
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Audio Files or a ZIP Archive",
            str(self.backend.project_root),
            "Audio / ZIP (*.wav *.mp3 *.flac *.ogg *.opus *.m4a *.aac *.zip);;All Files (*.*)",
        )
        if not paths:
            return
        self.import_ds_btn.setEnabled(False)
        self._upload_worker = GeneratorWorker(
            self.backend.import_training_dataset, paths, self.model_name_edit.text().strip(), parent=self
        )

        def _upd(item):
            status, installed_path = item
            self.import_ds_log.setText(str(status))
            if installed_path:
                self.dataset_edit.setText(str(installed_path))

        def _ok(_last):
            self.import_ds_btn.setEnabled(True)
            self.refresh_datasets()

        def _err(msg):
            self.import_ds_log.setText(msg)
            self.import_ds_btn.setEnabled(True)

        self._upload_worker.update.connect(_upd)
        self._upload_worker.finished_ok.connect(_ok)
        self._upload_worker.failed.connect(_err)
        self._upload_worker.start()

    def _delete_dataset(self) -> None:
        selected = self.remove_ds_combo.currentText()
        if not selected:
            return
        ans = QMessageBox.question(
            self,
            "Delete Dataset",
            f"Permanently delete '{selected}' inside app/datasets/?\nOriginal recordings outside datasets/ are untouched.",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            msg, ds_list, new_path = self.backend.delete_training_dataset(selected, self.dataset_edit.text())
            self.import_ds_log.setText(msg)
            self.refresh_datasets(ds_list)
            self.dataset_edit.setText(new_path)
        except Exception as exc:
            self.import_ds_log.setText(f"Delete failed: {exc}")

    def _pick_file(self, target: QLineEdit, filt: str) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Select File", str(self.backend.project_root), filt + ";;All Files (*.*)")
        if p:
            target.setText(p)

    def _save_custom_embedder(self) -> None:
        if self._embed_inst_worker and self._embed_inst_worker.isRunning():
            return
        self.ce_save_btn.setEnabled(False)
        self._embed_inst_worker = CallableWorker(
            self.backend.install_custom_embedder,
            self.ce_folder_edit.text(),
            self.ce_bin_edit.text(),
            self.ce_json_edit.text(),
            parent=self,
        )

        def _ok(res):
            msg, _names = res
            self.ce_status_lbl.setText(msg)
            self.ce_save_btn.setEnabled(True)
            self.refresh_downloaded_weights()

        def _err(msg):
            self.ce_status_lbl.setText(msg)
            self.ce_save_btn.setEnabled(True)

        self._embed_inst_worker.finished_ok.connect(_ok)
        self._embed_inst_worker.failed.connect(_err)
        self._embed_inst_worker.start()

    def run_dataset_check(self) -> None:
        if not self.backend.initialized or (self._check_worker and self._check_worker.isRunning()):
            return
        self.chk_btn.setEnabled(False)
        self._check_worker = GeneratorWorker(
            self.backend.scan_dataset,
            self.dataset_edit.text().strip(),
            float(self.chk_silence_slider.value()),
            self.chk_sec_spin.value(),
            float(self.chk_vol_slider.value()),
            parent=self,
        )

        def _upd(item):
            status, report_md, scan, names = item
            self.chk_log_lbl.setText(str(status))
            self.chk_report_view.set_markdown(report_md)
            self._dataset_scan = scan
            if names:
                cur = self.chk_rec_combo.currentText()
                self.chk_rec_combo.clear()
                self.chk_rec_combo.addItems(names)
                if cur in names:
                    self.chk_rec_combo.setCurrentText(cur)

        self._check_worker.update.connect(_upd)
        self._check_worker.progress.connect(self.studio.set_progress)
        self._check_worker.finished_ok.connect(lambda _: self.chk_btn.setEnabled(True))
        self._check_worker.failed.connect(lambda msg: (self.chk_log_lbl.setText(msg), self.chk_btn.setEnabled(True)))
        self._check_worker.start()

    def _load_checker_preview(self) -> None:
        if not self.backend.initialized:
            return
        msg, wav_path = self.backend.preview_dataset_recording(
            self._dataset_scan,
            self.chk_rec_combo.currentText(),
            self.chk_offset_spin.value(),
            self.chk_gap_sw.isChecked(),
        )
        self.chk_prev_status.setText(msg)
        if wav_path:
            self.chk_player.set_audio_path(wav_path, self.chk_rec_combo.currentText())

    def refresh_training_previews(self) -> None:
        if not self.backend.initialized:
            return
        status, audio_path, choices = self.backend.read_training_preview(
            self.model_name_edit.text().strip(), self.prev_history_combo.currentText() or None
        )
        self.prev_log_lbl.setText(status)
        self.prev_history_combo.blockSignals(True)
        self.prev_history_combo.clear()
        self.prev_history_combo.addItems(choices)
        if choices:
            self.prev_history_combo.setCurrentIndex(len(choices) - 1)
        self.prev_history_combo.blockSignals(False)
        if audio_path:
            self.prev_player.set_audio_path(audio_path, Path(audio_path).name)

    def _on_preview_selected(self, text: str) -> None:
        if not self.backend.initialized or not text:
            return
        status, audio_path, _ = self.backend.read_training_preview(self.model_name_edit.text().strip(), text)
        self.prev_log_lbl.setText(status)
        if audio_path:
            self.prev_player.set_audio_path(audio_path, Path(audio_path).name)

    def _test_alerts(self) -> None:
        if not self.backend.initialized:
            return
        msg = self.backend.test_training_alerts(self.notif_desktop_sw.isChecked(), self.notif_sound_sw.isChecked())
        self.notif_status_lbl.setText(msg)

    def add_to_queue(self) -> None:
        if not self.backend.initialized:
            return
        try:
            msg = self.backend.queue_add(
                exp_dir1=self.model_name_edit.text().strip(),
                sr2=self.sr_combo.currentText(),
                if_f0_3=self.pitch_guidance_sw.isChecked(),
                spk_id5=self.speaker_spin.value(),
                save_epoch10=self.save_freq_slider.value(),
                total_epoch11=self.epochs_slider.value(),
                batch_size12=self.batch_slider.value(),
                if_save_latest13="是" if self.save_latest_sw.isChecked() else "否",
                pretrained_G14=self.pretrain_g,
                pretrained_D15=self.pretrain_d,
                gpus16=self.gpus16_edit.text().strip(),
                if_cache_gpu17="是" if self.cache_gpu_sw.isChecked() else "否",
                if_save_every_weights18="是" if self.save_every_sw.isChecked() else "否",
                version19="v2",
                training_precision=self.precision_combo.currentData(),
                preview_enabled=self.preview_enabled_sw.isChecked(),
                preview_source=self.prev_src_edit.text().strip() or None,
                preview_every=self.prev_every_slider.value(),
                preview_pitch=self.prev_pitch_slider.value(),
                preview_method=self.prev_method_combo.currentText(),
                notification_desktop=self.notif_desktop_sw.isChecked(),
                notification_sound=self.notif_sound_sw.isChecked(),
                trainset_dir4=self.dataset_edit.text().strip(),
                training_vocoder=self.vocoder_combo.currentText(),
                training_embedder=self.embedder_combo.currentText(),
                silent_training_files=self.silent_slider.value(),
                training_target_mode=self.target_combo.currentText(),
                training_total_steps=self.total_steps_spin.value(),
                index_algorithm_control=self.index_algo_combo.currentText(),
                pretrain_selector=self.pretrain_combo.currentText(),
                np7=self.cpu_slider.value(),
                gpus6=self.gpus6_edit.text().strip(),
                gpus_rmvpe=self.gpus_rmvpe_edit.text().strip(),
                f0method8=self.f0_method_combo.currentText(),
                auto_prepare=self.queue_auto_prepare_sw.isChecked(),
                automatic_precision_enabled=(self.precision_combo.currentText() == "Automatic"),
                change_saved_precision=(self.precision_combo.currentText() != "Automatic"),
                generator_ema=self.ema_switch.isChecked(),
            )
            self.queue_action_lbl.setText(msg)
        except Exception as exc:
            self.queue_action_lbl.setText(f"Cannot add training job: {exc}")
        self.refresh_queue()

    def start_queue(self) -> None:
        if not self.backend.initialized:
            return
        try:
            self.queue_action_lbl.setText(self.backend.queue_start())
        except Exception as exc:
            self.queue_action_lbl.setText(str(exc))
        self.refresh_queue()

    def pause_queue(self) -> None:
        if not self.backend.initialized:
            return
        self.queue_action_lbl.setText(self.backend.queue_pause())
        self.refresh_queue()

    def retry_queue_job(self) -> None:
        if not self.backend.initialized:
            return
        try:
            self.queue_action_lbl.setText(self.backend.queue_retry(self.queue_job_combo.currentText()))
        except Exception as exc:
            self.queue_action_lbl.setText(str(exc))
        self.refresh_queue()

    def remove_queue_job(self) -> None:
        if not self.backend.initialized:
            return
        try:
            self.queue_action_lbl.setText(self.backend.queue_remove(self.queue_job_combo.currentText()))
        except Exception as exc:
            self.queue_action_lbl.setText(str(exc))
        self.refresh_queue()

    def refresh_queue(self) -> None:
        if not self.backend.initialized:
            return
        data = self.backend.queue_display(self.queue_job_combo.currentText() or None)
        jobs = data["jobs"]
        self.queue_table.setRowCount(len(jobs))
        for r, job in enumerate(jobs):
            for c, val in enumerate(
                (job["order"], job["name"], job["status"], job["target"], job["batch"], job["precision"])
            ):
                item = self.queue_table.item(r, c)
                if item is None:
                    self.queue_table.setItem(r, c, QTableWidgetItem(str(val)))
                elif item.text() != str(val):
                    item.setText(str(val))

        cur = self.queue_job_combo.currentText()
        with QSignalBlocker(self.queue_job_combo):
            if data["choices"] != [self.queue_job_combo.itemText(i) for i in range(self.queue_job_combo.count())]:
                self.queue_job_combo.clear()
                self.queue_job_combo.addItems(data["choices"])
            self.queue_job_combo.setCurrentText(data["selected"] or cur)
        if self.queue_log_box.toPlainText() != data["log"]:
            self.queue_log_box.setPlainText(data["log"])

    def set_volume(self, vol: int) -> None:
        self.chk_player.set_volume(vol)
        self.prev_player.set_volume(vol)

    def cleanup(self) -> None:
        self.queue_timer.stop()
        self.chk_player.cleanup()
        self.prev_player.cleanup()
