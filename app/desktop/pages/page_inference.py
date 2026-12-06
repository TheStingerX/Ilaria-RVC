"""Sidebar Page 1: Inference (Shared Voice Model bar + Single & Batch Inference)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import re
import uuid
import wave

from PySide6.QtCore import QProcess, QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from audio_player import WaveformAudioPlayer, find_ffmpeg
from rvc_backend import AUTO_INFERENCE_EMBEDDER, RVCBackend
from theme import (
    CollapsibleSection,
    DropPathLineEdit,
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
    set_badge,
)
from workers import CallableWorker, GeneratorWorker


def _directshow_audio_inputs(output: str) -> list[tuple[str, str]]:
    devices = []
    audio_section = False
    last_audio = False
    for line in output.splitlines():
        if "DirectShow audio devices" in line or "DirectShow video devices" in line:
            audio_section = "DirectShow audio devices" in line
            last_audio = False
        elif match := re.search(r'Alternative name "(.*)"', line):
            if last_audio:
                devices[-1] = (devices[-1][0], match[1])
        elif match := re.search(r'\]\s+"(.*)"(?: \((audio|video)\))?\s*$', line):
            last_audio = match[2] == "audio" or (match[2] is None and audio_section)
            if last_audio:
                devices.append((match[1], match[1]))
    return devices


class _MicrophoneInput(QWidget):
    recorded = Signal(str)

    def __init__(self, temp_dir):
        super().__init__()
        self.temp_dir = Path(temp_dir)
        self._file = None
        self._process = QProcess(self)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._process_error)
        self._scan = QProcess(self)
        self._scan.finished.connect(self._devices_ready)
        self._scan.errorOccurred.connect(self._scan_error)
        self._scan_timeout = QTimer(self)
        self._scan_timeout.setSingleShot(True)
        self._scan_timeout.timeout.connect(self._scan.kill)
        self._stop_timeout = QTimer(self)
        self._stop_timeout.setSingleShot(True)
        self._stop_timeout.timeout.connect(self._process.kill)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        toggle, self.enabled_switch = make_switch_row("Use microphone")
        layout.addWidget(toggle)
        self.controls = QWidget()
        layout.addWidget(self.controls)
        controls_layout = QVBoxLayout(self.controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(make_label("Input device", "muted"))
        self.device = configure_combo(QComboBox())
        row.addWidget(self.device, 1)
        self.refresh = make_button("Refresh devices", self.refresh_devices,
                                   tooltip="Scan again after connecting or disconnecting a microphone.")
        row.addWidget(self.refresh)
        self.record = make_button("Record", self._record_or_stop)
        self.record.setEnabled(False)
        row.addWidget(self.record)
        controls_layout.addLayout(row)
        self.status = make_label("", "muted", word_wrap=True)
        controls_layout.addWidget(self.status)
        self.controls.hide()
        self.enabled_switch.toggled.connect(self._toggle)

    def _toggle(self, enabled):
        self.controls.setVisible(enabled)
        if enabled:
            self.refresh_devices()

    def refresh_devices(self):
        if self._scan.state() != QProcess.ProcessState.NotRunning:
            return
        self.device.setEnabled(False)
        self.record.setEnabled(False)
        self.refresh.setEnabled(False)
        self.status.setText("Looking for audio inputs…")
        if os.name == "nt":
            program = find_ffmpeg()
            args = ["-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
        else:
            program = "pactl"
            args = ["list", "short", "sources"]
        if not program:
            self._show_devices([])
            return
        self._scan.start(program, args)
        self._scan_timeout.start(5000)

    def _scan_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._show_devices([] if os.name == "nt" else [("System default", "default")])

    def _devices_ready(self, *_):
        self._scan_timeout.stop()
        if os.name == "nt":
            devices = _directshow_audio_inputs(bytes(self._scan.readAllStandardError()).decode("utf-8", "replace"))
        else:
            output = bytes(self._scan.readAllStandardOutput()).decode("utf-8", "replace")
            devices = [("System default", "default")]
            for line in output.splitlines():
                parts = line.split()
                if len(parts) >= 2 and not parts[1].endswith(".monitor"):
                    devices.append((parts[1], parts[1]))
        self._show_devices(devices)

    def _show_devices(self, devices):
        selected = self.device.currentData()
        self.refresh.setEnabled(True)
        self.device.clear()
        for label, source in devices:
            self.device.addItem(label, source)
        index = self.device.findData(selected) if selected is not None else -1
        if index >= 0:
            self.device.setCurrentIndex(index)
        self.device.setEnabled(bool(devices))
        self.record.setEnabled(bool(devices))
        self.status.setText("Choose an input and press Record." if devices else
                            "No microphone found. Connect a microphone and press Refresh devices.")

    def _record_or_stop(self):
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self.record.setEnabled(False)
            self.status.setText("Saving recording…")
            self._process.write(b"q")
            self._stop_timeout.start(5000)
            return
        source = self.device.currentData()
        program = find_ffmpeg()
        if not source or not program:
            self.status.setText("Choose an input and make sure FFmpeg is installed.")
            return
        try:
            folder = self.temp_dir / "microphone"
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.status.setText(f"Could not create the recording folder: {error}")
            return
        self._file = folder / f"microphone-{uuid.uuid4().hex}.wav"
        input_args = ["-f", "dshow", "-i", f"audio={source}"] if os.name == "nt" else ["-f", "pulse", "-i", source]
        self.device.setEnabled(False)
        self.refresh.setEnabled(False)
        self.enabled_switch.setEnabled(False)
        self.record.setText("Stop recording")
        self.status.setText("Recording…")
        self._process.start(program, ["-hide_banner", "-loglevel", "error", *input_args,
                                      "-vn", "-ac", "1", "-c:a", "pcm_s16le", str(self._file)])

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finished(1)

    def _finished(self, code, *_):
        self._stop_timeout.stop()
        path, self._file = self._file, None
        if path is None:
            return
        self.device.setEnabled(True)
        self.refresh.setEnabled(True)
        self.enabled_switch.setEnabled(True)
        self.record.setEnabled(True)
        self.record.setText("Record")
        error = bytes(self._process.readAllStandardError()).decode("utf-8", "replace").strip()
        try:
            with wave.open(str(path), "rb") as wav:
                valid = code == 0 and wav.getnframes() > 0
        except (OSError, EOFError, wave.Error):
            valid = False
        if valid:
            self.status.setText("Recording ready for conversion.")
            self.recorded.emit(str(path))
        else:
            path.unlink(missing_ok=True)
            self.status.setText(error.splitlines()[-1] if error else "No audio was recorded.")

    def cleanup(self):
        for process in (self._scan, self._process):
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(1000)


class _InferenceOptionsPanel(QWidget):
    """Reusable core/audio-processing/embedder/high-register control set for Single or Batch."""

    def __init__(self, backend: RVCBackend, prefix: str, audio_source_fn, studio, parent=None):
        super().__init__(parent)
        self.setObjectName("transparent")
        self.backend = backend
        self.prefix = prefix
        self._audio_source_fn = audio_source_fn
        self.studio = studio
        self._preview_worker: CallableWorker | None = None
        self._install_worker: CallableWorker | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # Core Inference Settings
        self.core_sec = CollapsibleSection("Core Inference Settings", expanded=False)
        core_l = self.core_sec.content_layout()

        spk_row = QHBoxLayout()
        spk_row.addWidget(make_label("Speaker ID:", "muted"))
        self.speaker_spin = QSpinBox()
        self.speaker_spin.setRange(0, 2333)
        self.speaker_spin.setValue(0)
        spk_row.addWidget(self.speaker_spin)
        spk_row.addStretch()
        core_l.addLayout(spk_row)

        resamp_w, self.resample_slider, _ = make_slider_row(
            "Resampling (0 = model native rate, >=16000 Hz)", 0, 48000, 0, step=100, suffix=" Hz"
        )
        core_l.addWidget(resamp_w)

        rms_w, _, self.rms_spin = make_double_slider_row(
            "Volume Envelope Mix (0 = source, 1 = output)", 0.0, 1.0, 0.25, step=0.01
        )
        core_l.addWidget(rms_w)

        prot_w, _, self.protect_spin = make_double_slider_row(
            "Protect Consonants & Breaths (0.5 = off)", 0.0, 0.5, 0.33, step=0.01
        )
        core_l.addWidget(prot_w)

        filt_w, self.filter_slider, _ = make_slider_row(
            "Harvest Median Filter (>=3 enables smoothing)", 0, 7, 3, step=1
        )
        core_l.addWidget(filt_w)

        self.f0_file_row = QWidget()
        self.f0_file_row.setObjectName("transparent")
        f0_lay = QHBoxLayout(self.f0_file_row)
        f0_lay.setContentsMargins(0, 0, 0, 0)
        f0_lay.addWidget(make_label("F0 curve file (optional):", "muted"))
        self.f0_file_edit = DropPathLineEdit("Optional custom F0 curve file")
        f0_lay.addWidget(self.f0_file_edit, 1)
        f0_lay.addWidget(make_button("Browse…", self._browse_f0_file))
        core_l.addWidget(self.f0_file_row)
        lay.addWidget(self.core_sec)

        # Audio Processing
        self.audio_sec = CollapsibleSection("Audio Processing", expanded=False)
        ap_l = self.audio_sec.content_layout()

        split_row, self.split_sw = make_switch_row(
            "Split Audio", "Split at quiet pauses while preserving timing"
        )
        ap_l.addWidget(split_row)

        tune_row, self.autotune_sw = make_switch_row(
            "Autotune", "Snap voiced pitch toward the nearest chromatic note"
        )
        ap_l.addWidget(tune_row)
        self.tune_strength_w, _, self.tune_strength_spin = make_double_slider_row(
            "Autotune Strength", 0.0, 1.0, 1.0, step=0.05
        )
        self.tune_strength_w.setVisible(False)
        self.autotune_sw.toggled.connect(self.tune_strength_w.setVisible)
        ap_l.addWidget(self.tune_strength_w)

        prop_row, self.proposed_sw = make_switch_row(
            "Proposed Pitch", "Apply limited pitch shift toward Target Pitch (Hz)"
        )
        ap_l.addWidget(prop_row)
        self.target_pitch_w, self.target_pitch_slider, _ = make_slider_row(
            "Target Pitch (Hz)", 50, 1200, 155, step=1, suffix=" Hz"
        )
        self.target_pitch_w.setVisible(False)
        self.proposed_sw.toggled.connect(self.target_pitch_w.setVisible)
        ap_l.addWidget(self.target_pitch_w)

        clean_row, self.clean_sw = make_switch_row(
            "Clean Audio", "Reduce background noise after conversion"
        )
        ap_l.addWidget(clean_row)
        self.clean_strength_w, _, self.clean_strength_spin = make_double_slider_row(
            "Clean Strength", 0.0, 1.0, 0.5, step=0.05
        )
        self.clean_strength_w.setVisible(False)
        self.clean_sw.toggled.connect(self.clean_strength_w.setVisible)
        ap_l.addWidget(self.clean_strength_w)

        form_row, self.formant_sw = make_switch_row(
            "Formant Shifting", "Adjust vocal resonance before conversion (1.0 = neutral)"
        )
        ap_l.addWidget(form_row)
        self.formant_ratio_w, _, self.formant_ratio_spin = make_double_slider_row(
            "Formant Ratio", 0.7, 1.4, 1.0, step=0.01
        )
        self.formant_ratio_w.setVisible(False)
        self.formant_sw.toggled.connect(self.formant_ratio_w.setVisible)
        ap_l.addWidget(self.formant_ratio_w)

        post_row, self.post_sw = make_switch_row(
            "Post-Process", "Apply mastering effects, pitch shift, gain, and limiter"
        )
        ap_l.addWidget(post_row)
        self.post_box = QWidget()
        self.post_box.setObjectName("transparent")
        pb_lay = QVBoxLayout(self.post_box)
        pb_lay.setContentsMargins(10, 4, 0, 0)
        pb_lay.setSpacing(6)
        pb_lay.addWidget(make_label("Effects:", "muted"))
        self.effects_grid = QGridLayout()
        self.effects_grid.setSpacing(6)
        self.effect_checks: dict[str, QCheckBox] = {}
        pb_lay.addLayout(self.effects_grid)

        pp_w, self.post_pitch_slider, _ = make_slider_row(
            "Post Pitch Shift (semitones)", -12, 12, 0, step=1
        )
        gain_w, _, self.gain_spin = make_double_slider_row("Gain (dB)", -24.0, 24.0, 0.0, step=0.5, decimals=1, suffix=" dB")
        lim_w, _, self.limiter_spin = make_double_slider_row("Limiter Threshold (dBFS)", -24.0, 0.0, -6.0, step=0.5, decimals=1, suffix=" dBFS")
        pb_lay.addWidget(pp_w)
        pb_lay.addWidget(gain_w)
        pb_lay.addWidget(lim_w)
        self.post_box.setVisible(False)
        self.post_sw.toggled.connect(self.post_box.setVisible)
        ap_l.addWidget(self.post_box)
        lay.addWidget(self.audio_sec)

        # Embedder Settings
        self.embed_sec = CollapsibleSection("Embedder Settings", expanded=False)
        em_l = self.embed_sec.content_layout()
        em_l.addWidget(
            make_label(
                "Auto uses the embedder stored in the voice model. If switching embedders, set Index Ratio to 0 unless your index matches.",
                "muted",
                word_wrap=True,
            )
        )
        em_row = QHBoxLayout()
        em_row.addWidget(make_label("Embedder Model:", "muted"))
        self.embedder_combo = configure_combo(QComboBox())
        self.embedder_combo.addItem(AUTO_INFERENCE_EMBEDDER)
        em_row.addWidget(self.embedder_combo, 1)
        em_l.addLayout(em_row)

        self.custom_embed_box = QWidget()
        self.custom_embed_box.setObjectName("transparent")
        ce_l = QVBoxLayout(self.custom_embed_box)
        ce_l.setContentsMargins(0, 4, 0, 0)
        ce_l.setSpacing(6)

        ce_sel = QHBoxLayout()
        ce_sel.addWidget(make_label("Custom Embedder:", "muted"))
        self.custom_embed_combo = configure_combo(QComboBox())
        ce_sel.addWidget(self.custom_embed_combo, 1)
        ce_sel.addWidget(make_button("Refresh", self.refresh_custom_embedders))
        ce_l.addLayout(ce_sel)

        inst_card, inst_l = make_subcard("Install Custom Embedder")
        self.ce_folder_edit = DropPathLineEdit("Folder Name (e.g. my_hubert)")
        inst_l.addWidget(self.ce_folder_edit)

        bin_row = QHBoxLayout()
        self.ce_bin_edit = DropPathLineEdit("Select .bin weights file")
        bin_row.addWidget(self.ce_bin_edit, 1)
        bin_row.addWidget(make_button("Browse .bin…", self._browse_ce_bin))
        inst_l.addLayout(bin_row)

        json_row = QHBoxLayout()
        self.ce_json_edit = DropPathLineEdit("Select config.json file")
        json_row.addWidget(self.ce_json_edit, 1)
        json_row.addWidget(make_button("Browse .json…", self._browse_ce_json))
        inst_l.addLayout(json_row)

        inst_act = QHBoxLayout()
        self.ce_install_btn = make_button("Install Custom Embedder", self._install_custom_embedder, "primary")
        self.ce_status_lbl = make_label("", "muted", word_wrap=True)
        inst_act.addWidget(self.ce_install_btn)
        inst_act.addWidget(self.ce_status_lbl, 1)
        inst_l.addLayout(inst_act)
        ce_l.addWidget(inst_card)

        self.custom_embed_box.setVisible(False)
        self.embedder_combo.currentTextChanged.connect(lambda txt: self.custom_embed_box.setVisible(txt == "custom"))
        em_l.addWidget(self.custom_embed_box)
        lay.addWidget(self.embed_sec)

        # RMVPE High Register
        self.hr_sec = CollapsibleSection("RMVPE High Register", expanded=False)
        hr_l = self.hr_sec.content_layout()
        hr_row, self.hr_sw = make_switch_row(
            "Enable High Register",
            "Correct octave errors on very high singing notes (RMVPE only; preview tests first 30s)",
        )
        hr_l.addWidget(hr_row)

        hr_top = QHBoxLayout()
        hr_top.addWidget(make_label("Mode:", "muted"))
        self.hr_mode_combo = configure_combo(QComboBox())
        self.hr_mode_combo.addItems(["true_pitch", "fold"])
        hr_top.addWidget(self.hr_mode_combo)
        hr_top.addWidget(make_label("Sensitivity:", "muted"))
        self.hr_sens_combo = configure_combo(QComboBox())
        self.hr_sens_combo.addItems(["Conservative", "Balanced", "Sensitive"])
        self.hr_sens_combo.setCurrentText("Balanced")
        hr_top.addWidget(self.hr_sens_combo)
        hr_top.addStretch()
        hr_l.addLayout(hr_top)

        ceil_w, self.hr_ceiling_slider, _ = make_slider_row("Maximum F0 (Hz)", 1000, 2000, 1250, step=10, suffix=" Hz")
        thr_w, self.hr_thresh_slider, _ = make_slider_row("Activation Threshold (Hz)", 800, 1500, 1040, step=10, suffix=" Hz")
        min_w, self.hr_min_slider, _ = make_slider_row("Minimum Note Duration (ms)", 0, 300, 60, step=10, suffix=" ms")
        hr_l.addWidget(ceil_w)
        hr_l.addWidget(thr_w)
        hr_l.addWidget(min_w)

        prev_bar = QHBoxLayout()
        self.hr_preview_btn = make_button("Preview Original && Corrected F0", self._preview_high_register)
        self.hr_status_lbl = make_label("", "muted", word_wrap=True)
        prev_bar.addWidget(self.hr_preview_btn)
        prev_bar.addWidget(self.hr_status_lbl, 1)
        hr_l.addLayout(prev_bar)

        self.hr_plot_lbl = QLabel()
        self.hr_plot_lbl.setVisible(False)
        self.hr_plot_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hr_l.addWidget(self.hr_plot_lbl)
        lay.addWidget(self.hr_sec)

    def populate_backend_choices(self) -> None:
        effects = self.backend.post_effects_choices()
        for i in reversed(range(self.effects_grid.count())):
            item = self.effects_grid.takeAt(i)
            if item.widget():
                item.widget().deleteLater()
        self.effect_checks.clear()
        for idx, name in enumerate(effects):
            cb = QCheckBox(name)
            self.effect_checks[name] = cb
            self.effects_grid.addWidget(cb, idx // 3, idx % 3)

        cur_emb = self.embedder_combo.currentText()
        self.embedder_combo.clear()
        self.embedder_combo.addItems(self.backend.inference_embedder_choices())
        idx = self.embedder_combo.findText(cur_emb)
        if idx >= 0:
            self.embedder_combo.setCurrentIndex(idx)
        self.refresh_custom_embedders()

        try:
            self.backend.ensure_paths()
            from ilaria_rmvpe_high_register import SENSITIVITY
            cur_s = self.hr_sens_combo.currentText()
            self.hr_sens_combo.clear()
            self.hr_sens_combo.addItems(list(SENSITIVITY))
            if cur_s in SENSITIVITY:
                self.hr_sens_combo.setCurrentText(cur_s)
            elif "Balanced" in SENSITIVITY:
                self.hr_sens_combo.setCurrentText("Balanced")
        except Exception:
            pass

    def refresh_custom_embedders(self) -> None:
        if not self.backend.initialized:
            return
        cur = self.custom_embed_combo.currentText()
        names = self.backend.custom_embedder_names()
        self.custom_embed_combo.clear()
        self.custom_embed_combo.addItems(names)
        if cur in names:
            self.custom_embed_combo.setCurrentText(cur)

    def set_speaker_limit(self, max_spk: int) -> None:
        self.speaker_spin.setMaximum(max(0, int(max_spk)))
        if self.speaker_spin.value() > max_spk:
            self.speaker_spin.setValue(0)

    def build_options(self) -> dict:
        selected_effects = [name for name, cb in self.effect_checks.items() if cb.isChecked()]
        return self.backend.build_inference_options(
            split_audio=self.split_sw.isChecked(),
            autotune=self.autotune_sw.isChecked(),
            autotune_strength=self.tune_strength_spin.value(),
            proposed_pitch=self.proposed_sw.isChecked(),
            target_pitch=self.target_pitch_slider.value(),
            clean_audio=self.clean_sw.isChecked(),
            clean_strength=self.clean_strength_spin.value(),
            formant=self.formant_sw.isChecked(),
            formant_ratio=self.formant_ratio_spin.value(),
            post_process=self.post_sw.isChecked(),
            effects=selected_effects,
            post_pitch=self.post_pitch_slider.value(),
            gain_db=self.gain_spin.value(),
            limiter_db=self.limiter_spin.value(),
            embedder_model=self.embedder_combo.currentText(),
            custom_embedder=self.custom_embed_combo.currentText(),
            high_register=self.hr_sw.isChecked() and self.hr_sec.isVisible(),
            high_mode=self.hr_mode_combo.currentText(),
            high_ceiling=self.hr_ceiling_slider.value(),
            high_threshold=self.hr_thresh_slider.value(),
            high_sensitivity=self.hr_sens_combo.currentText(),
            high_minimum_ms=self.hr_min_slider.value(),
        )

    def _browse_f0_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select F0 Curve File", str(self.backend.project_root), "All Files (*.*)")
        if path:
            self.f0_file_edit.setText(path)

    def _browse_ce_bin(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Custom Embedder .bin", str(self.backend.project_root), "PyTorch Weights (*.bin);;All Files (*.*)")
        if path:
            self.ce_bin_edit.setText(path)

    def _browse_ce_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Custom Embedder config.json", str(self.backend.project_root), "JSON Config (*.json);;All Files (*.*)")
        if path:
            self.ce_json_edit.setText(path)

    def _install_custom_embedder(self) -> None:
        if self._install_worker and self._install_worker.isRunning():
            return
        self.ce_install_btn.setEnabled(False)
        self.ce_status_lbl.setText("Installing custom embedder…")
        self._install_worker = CallableWorker(
            self.backend.install_custom_embedder,
            self.ce_folder_edit.text(),
            self.ce_bin_edit.text(),
            self.ce_json_edit.text(),
            parent=self,
        )

        def _ok(res):
            msg, names = res
            self.ce_status_lbl.setText(msg)
            self.custom_embed_combo.clear()
            self.custom_embed_combo.addItems(names)
            if names:
                self.custom_embed_combo.setCurrentIndex(len(names) - 1)
            self.ce_install_btn.setEnabled(True)

        def _err(msg):
            self.ce_status_lbl.setText(msg)
            self.ce_install_btn.setEnabled(True)

        self._install_worker.finished_ok.connect(_ok)
        self._install_worker.failed.connect(_err)
        self._install_worker.start()

    def _preview_high_register(self) -> None:
        if self._preview_worker and self._preview_worker.isRunning():
            return
        audio_path = self._audio_source_fn()
        if not audio_path:
            self.hr_status_lbl.setText("Select an input audio file first.")
            return
        self.hr_preview_btn.setEnabled(False)
        self.hr_status_lbl.setText("Computing RMVPE F0 preview…")
        self._preview_worker = CallableWorker(
            self.backend.preview_rmvpe_high_register,
            audio_path,
            self.hr_mode_combo.currentText(),
            self.hr_ceiling_slider.value(),
            self.hr_thresh_slider.value(),
            self.hr_sens_combo.currentText(),
            self.hr_min_slider.value(),
            parent=self,
        )

        def _ok(png_bytes: bytes):
            pix = QPixmap()
            pix.loadFromData(png_bytes)
            self.hr_plot_lbl.setPixmap(
                pix.scaledToWidth(min(740, max(420, self.width() - 40)), Qt.TransformationMode.SmoothTransformation)
            )
            self.hr_plot_lbl.setVisible(True)
            self.hr_status_lbl.setText("F0 preview ready (first 30 seconds).")
            self.hr_preview_btn.setEnabled(True)

        def _err(msg: str):
            self.hr_status_lbl.setText(msg)
            self.hr_preview_btn.setEnabled(True)

        self._preview_worker.finished_ok.connect(_ok)
        self._preview_worker.failed.connect(_err)
        self._preview_worker.start()


class InferencePage(QWidget):
    """Inference workspace with shared Voice Model bar + Single/Batch Conversion."""

    voice_changed = Signal(dict)
    voice_loading_changed = Signal(bool, str)
    models_refreshed = Signal(list, list)

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, initial_volume: int = 80, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._voice_worker: CallableWorker | None = None
        self._single_worker: CallableWorker | None = None
        self._batch_worker: GeneratorWorker | None = None
        self._syncing_voice = False
        self._last_voice_info: dict = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Shared Voice Model Bar
        voice_bar = QFrame()
        voice_bar.setObjectName("voiceBar")
        vb_lay = QVBoxLayout(voice_bar)
        vb_lay.setContentsMargins(14, 10, 14, 10)
        vb_lay.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(make_label("Voice Model:", "subsection"))
        self.voice_combo = configure_combo(QComboBox())
        self.voice_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.voice_combo.currentTextChanged.connect(self._on_voice_selected)
        row.addWidget(self.voice_combo, 1)

        self.refresh_btn = make_button("Refresh", self.refresh_models)
        self.unload_btn = make_button("Unload VRAM", self.unload_voice)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.unload_btn)

        self.voice_badge = make_badge("No voice loaded", "badge")
        row.addWidget(self.voice_badge)
        vb_lay.addLayout(row)

        self.voice_error_lbl = make_label("", "muted", word_wrap=True)
        self.voice_error_lbl.setVisible(False)
        vb_lay.addWidget(self.voice_error_lbl)
        root.addWidget(voice_bar)

        # Inner Tabs (Single Inference | Batch Inference)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_single_tab(compact, initial_volume)
        self._build_batch_tab(compact, initial_volume)

    def _build_single_tab(self, compact: bool, initial_volume: int) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        src_card, src_l = make_subcard("Input & Basic Controls")
        in_row = QHBoxLayout()
        in_row.addWidget(make_label("Audio to convert:", "muted"))
        self.single_audio_edit = DropPathLineEdit("Drop an audio file here or click Browse…")
        in_row.addWidget(self.single_audio_edit, 1)
        in_row.addWidget(make_button("Browse…", self._browse_single_audio))
        src_l.addLayout(in_row)
        self.single_microphone = _MicrophoneInput(self.backend.temp_dir)
        self.single_microphone.recorded.connect(self.single_audio_edit.setText)
        src_l.addWidget(self.single_microphone)

        pitch_w, self.single_pitch_slider, _ = make_slider_row("Pitch (semitones)", -24, 24, 0, step=1)
        src_l.addWidget(pitch_w)

        ctrl_grid = QGridLayout()
        ctrl_grid.setHorizontalSpacing(10)
        ctrl_grid.setVerticalSpacing(6)
        ctrl_grid.addWidget(make_label("Pitch Extraction", "muted"), 0, 0)
        ctrl_grid.addWidget(make_label("Export Format", "muted"), 0, 1)

        self.single_f0_combo = configure_combo(QComboBox())
        self.single_f0_combo.addItems(["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "crepe"])
        self.single_format_combo = configure_combo(QComboBox())
        self.single_format_combo.addItems(["wav", "mp3", "flac", "ogg", "m4a"])
        ctrl_grid.addWidget(self.single_f0_combo, 1, 0)
        ctrl_grid.addWidget(self.single_format_combo, 1, 1)
        src_l.addLayout(ctrl_grid)
        lay.addWidget(src_card)

        # Voice Index Card
        idx_card, idx_l = make_subcard("Feature Index")
        auto_row = QHBoxLayout()
        auto_row.addWidget(make_label("Auto-detect index:", "muted"))
        self.single_auto_index = configure_combo(QComboBox())
        auto_row.addWidget(self.single_auto_index, 1)
        idx_l.addLayout(auto_row)

        man_row = QHBoxLayout()
        man_row.addWidget(make_label("Manual index path:", "muted"))
        self.single_manual_index = DropPathLineEdit("Optional .index path (overrides dropdown when non-empty)")
        man_row.addWidget(self.single_manual_index, 1)
        man_row.addWidget(make_button("Browse…", lambda: self._browse_index(self.single_manual_index)))
        idx_l.addLayout(man_row)

        ir_w, _, self.single_index_rate = make_double_slider_row("Index Ratio (0 = disabled)", 0.0, 1.0, 0.0, step=0.01)
        idx_l.addWidget(ir_w)
        lay.addWidget(idx_card)

        self.single_opts = _InferenceOptionsPanel(
            self.backend, "single", lambda: self.single_audio_edit.text().strip(), self.studio
        )
        self.single_f0_combo.currentTextChanged.connect(
            lambda txt: self.single_opts.hr_sec.setVisible(txt == "rmvpe")
        )
        lay.addWidget(self.single_opts)

        act_row = QHBoxLayout()
        self.single_convert_btn = make_button("Convert Audio", self.run_single_conversion, "primary")
        self.single_convert_btn.setMinimumHeight(40)
        act_row.addWidget(self.single_convert_btn, 1)
        lay.addLayout(act_row)

        self.single_player = WaveformAudioPlayer("Converted Audio", initial_volume=initial_volume)
        lay.addWidget(self.single_player)

        log_card, log_l = make_subcard("Output Log")
        self.single_log = QPlainTextEdit()
        self.single_log.setObjectName("mono")
        self.single_log.setReadOnly(True)
        self.single_log.setMinimumHeight(110)
        self.single_log.setMaximumHeight(170)
        log_l.addWidget(self.single_log)
        lay.addWidget(log_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Single Inference")

    def _build_batch_tab(self, compact: bool, initial_volume: int) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        src_card, src_l = make_subcard("Batch Input & Output")
        self.batch_list = QListWidget()
        self.batch_list.setMinimumHeight(90)
        self.batch_list.setMaximumHeight(140)
        src_l.addWidget(self.batch_list)

        list_btns = QHBoxLayout()
        list_btns.addWidget(make_button("Add Audio Files…", self._add_batch_files))
        list_btns.addWidget(make_button("Remove Selected", self._remove_batch_selected))
        list_btns.addWidget(make_button("Clear List", self.batch_list.clear))
        list_btns.addStretch()
        src_l.addLayout(list_btns)
        self.batch_microphone = _MicrophoneInput(self.backend.temp_dir)
        self.batch_microphone.recorded.connect(self.batch_list.addItem)
        src_l.addWidget(self.batch_microphone)

        dir_row = QHBoxLayout()
        dir_row.addWidget(make_label("Or input folder:", "muted"))
        self.batch_dir_edit = DropPathLineEdit("Optional input folder path (overrides uploaded list)")
        dir_row.addWidget(self.batch_dir_edit, 1)
        dir_row.addWidget(make_button("Browse…", self._browse_batch_dir))
        src_l.addLayout(dir_row)

        out_row = QHBoxLayout()
        out_row.addWidget(make_label("Output folder:", "muted"))
        self.batch_out_edit = DropPathLineEdit("InferOutput")
        self.batch_out_edit.setText("InferOutput")
        out_row.addWidget(self.batch_out_edit, 1)
        out_row.addWidget(make_button("Browse…", self._browse_batch_out))
        out_row.addWidget(make_button("Open", self._open_batch_out))
        src_l.addLayout(out_row)

        pitch_w, self.batch_pitch_slider, _ = make_slider_row("Pitch (semitones)", -24, 24, 0, step=1)
        src_l.addWidget(pitch_w)

        ctrl_grid = QGridLayout()
        ctrl_grid.setHorizontalSpacing(10)
        ctrl_grid.setVerticalSpacing(6)
        ctrl_grid.addWidget(make_label("Pitch Extraction", "muted"), 0, 0)
        ctrl_grid.addWidget(make_label("Export Format", "muted"), 0, 1)

        self.batch_f0_combo = configure_combo(QComboBox())
        self.batch_f0_combo.addItems(["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "crepe"])
        self.batch_format_combo = configure_combo(QComboBox())
        self.batch_format_combo.addItems(["flac", "wav", "mp3", "ogg", "m4a"])
        ctrl_grid.addWidget(self.batch_f0_combo, 1, 0)
        ctrl_grid.addWidget(self.batch_format_combo, 1, 1)
        src_l.addLayout(ctrl_grid)
        lay.addWidget(src_card)

        idx_card, idx_l = make_subcard("Feature Index")
        auto_row = QHBoxLayout()
        auto_row.addWidget(make_label("Auto-detect index:", "muted"))
        self.batch_auto_index = configure_combo(QComboBox())
        auto_row.addWidget(self.batch_auto_index, 1)
        idx_l.addLayout(auto_row)

        man_row = QHBoxLayout()
        man_row.addWidget(make_label("Manual index path:", "muted"))
        self.batch_manual_index = DropPathLineEdit("Optional .index path")
        man_row.addWidget(self.batch_manual_index, 1)
        man_row.addWidget(make_button("Browse…", lambda: self._browse_index(self.batch_manual_index)))
        idx_l.addLayout(man_row)

        ir_w, _, self.batch_index_rate = make_double_slider_row("Index Ratio (0 = disabled)", 0.0, 1.0, 0.0, step=0.01)
        idx_l.addWidget(ir_w)
        lay.addWidget(idx_card)

        def _first_batch_audio() -> str:
            if self.batch_list.count() > 0:
                return self.batch_list.item(0).text()
            folder = self.batch_dir_edit.text().strip()
            if folder and Path(folder).is_dir():
                for child in sorted(Path(folder).iterdir()):
                    if child.is_file():
                        return str(child)
            return ""

        self.batch_opts = _InferenceOptionsPanel(self.backend, "batch", _first_batch_audio, self.studio)
        self.batch_opts.f0_file_row.setVisible(False)
        self.batch_f0_combo.currentTextChanged.connect(
            lambda txt: self.batch_opts.hr_sec.setVisible(txt == "rmvpe")
        )
        lay.addWidget(self.batch_opts)

        self.batch_convert_btn = make_button("Convert Batch", self.run_batch_conversion, "primary")
        self.batch_convert_btn.setMinimumHeight(40)
        lay.addWidget(self.batch_convert_btn)

        self.batch_player = WaveformAudioPlayer("Latest Batch Output", initial_volume=initial_volume)
        lay.addWidget(self.batch_player)

        log_card, log_l = make_subcard("Batch Output Log")
        self.batch_log = QPlainTextEdit()
        self.batch_log.setObjectName("mono")
        self.batch_log.setReadOnly(True)
        self.batch_log.setMinimumHeight(120)
        self.batch_log.setMaximumHeight(200)
        log_l.addWidget(self.batch_log)
        lay.addWidget(log_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Batch Inference")

    def on_backend_ready(self, summary: dict) -> None:
        methods = self.backend.pitch_methods_inference()
        for combo in (self.single_f0_combo, self.batch_f0_combo):
            cur = combo.currentText()
            combo.clear()
            combo.addItems(methods)
            if cur in methods:
                combo.setCurrentText(cur)
        self.single_opts.populate_backend_choices()
        self.batch_opts.populate_backend_choices()
        self.refresh_models(
            summary.get("models"),
            summary.get("indexes"),
            auto_load=not getattr(self.studio, "_smoke_test", False),
        )

    def refresh_models(self, models=None, indexes=None, *, auto_load: bool = True) -> None:
        if not self.backend.initialized:
            return
        if not isinstance(models, (list, tuple)) or not isinstance(indexes, (list, tuple)):
            models, indexes = self.backend.list_models_and_indexes()

        prev = self.voice_combo.currentText()
        self._syncing_voice = True
        try:
            self.voice_combo.clear()
            self.voice_combo.addItems(models)
            for idx_combo in (self.single_auto_index, self.batch_auto_index):
                cur_idx = idx_combo.currentText()
                idx_combo.clear()
                idx_combo.addItem("")
                idx_combo.addItems(indexes)
                if cur_idx in indexes:
                    idx_combo.setCurrentText(cur_idx)
            if prev in models:
                self.voice_combo.setCurrentText(prev)
            elif models:
                self.voice_combo.setCurrentIndex(0)
        finally:
            self._syncing_voice = False

        self.models_refreshed.emit(list(models), list(indexes))

        if auto_load and self.voice_combo.currentText():
            self._on_voice_selected(self.voice_combo.currentText())

    def select_voice(self, sid: str) -> None:
        if not self.backend.initialized:
            return
        if self._voice_worker and self._voice_worker.isRunning():
            return
        self._syncing_voice = True
        try:
            if sid and self.voice_combo.findText(sid) >= 0:
                self.voice_combo.setCurrentText(sid)
            elif not sid:
                self.voice_combo.setCurrentIndex(-1)
        finally:
            self._syncing_voice = False
        self._load_voice_async(sid)

    def _on_voice_selected(self, sid: str) -> None:
        if self._syncing_voice or not self.backend.initialized:
            return
        if not sid:
            return
        self._load_voice_async(sid)

    def unload_voice(self) -> None:
        if not self.backend.initialized:
            return
        self._syncing_voice = True
        try:
            self.voice_combo.setCurrentIndex(-1)
        finally:
            self._syncing_voice = False
        self._load_voice_async("")

    def _load_voice_async(self, sid: str) -> None:
        if self._voice_worker and self._voice_worker.isRunning():
            return
        self.voice_loading_changed.emit(True, sid)
        set_badge(self.voice_badge, "Loading…" if sid else "Unloading…", "badgeWarn")
        self.voice_error_lbl.setVisible(False)
        self.voice_combo.setEnabled(False)
        self.refresh_btn.setEnabled(False)
        self.unload_btn.setEnabled(False)

        self._voice_worker = CallableWorker(self.backend.select_voice, sid, parent=self)

        def _done(info: dict):
            self._last_voice_info = info
            self.voice_combo.setEnabled(True)
            self.refresh_btn.setEnabled(True)
            self.unload_btn.setEnabled(True)

            if info.get("error"):
                set_badge(self.voice_badge, "Load failed", "badgeErr")
                self.voice_error_lbl.setText(info["error"])
                self.voice_error_lbl.setVisible(True)
            elif info.get("loaded"):
                sr_k = f"{info['tgt_sr'] // 1000}k" if info.get("tgt_sr") else ""
                f0_tag = "F0" if info.get("if_f0") else "No-F0"
                set_badge(
                    self.voice_badge,
                    f"{sr_k} · {info.get('version', 'v2')} · {f0_tag} · {info.get('vocoder', 'HiFi-GAN')}",
                    "badgeOk",
                )
            else:
                set_badge(self.voice_badge, "No voice loaded", "badge")

            max_spk = int(info.get("max_spk", 0))
            self.single_opts.set_speaker_limit(max_spk)
            self.batch_opts.set_speaker_limit(max_spk)
            self.single_opts.protect_spin.setEnabled(info.get("if_f0", 1) != 0)
            self.batch_opts.protect_spin.setEnabled(info.get("if_f0", 1) != 0)

            matched = info.get("matched_index", "")
            for auto_cb, man_edit in (
                (self.single_auto_index, self.single_manual_index),
                (self.batch_auto_index, self.batch_manual_index),
            ):
                if matched and auto_cb.findText(matched) >= 0:
                    auto_cb.setCurrentText(matched)
                elif not matched:
                    auto_cb.setCurrentIndex(0)
                man_edit.setText(matched)

            self.voice_loading_changed.emit(False, sid)
            self.voice_changed.emit(info)

        def _err(msg: str):
            self.voice_combo.setEnabled(True)
            self.refresh_btn.setEnabled(True)
            self.unload_btn.setEnabled(True)
            set_badge(self.voice_badge, "Error", "badgeErr")
            self.voice_error_lbl.setText(msg)
            self.voice_error_lbl.setVisible(True)
            self.voice_loading_changed.emit(False, sid)
            self.voice_changed.emit({"loaded": False, "sid": sid, "error": msg})

        self._voice_worker.finished_ok.connect(_done)
        self._voice_worker.failed.connect(_err)
        self._voice_worker.start()

    def current_voice_info(self) -> dict:
        return dict(self._last_voice_info)

    def run_single_conversion(self) -> None:
        if not self.backend.initialized:
            return
        if self._single_worker and self._single_worker.isRunning():
            return
        try:
            options = self.single_opts.build_options()
        except ValueError as err:
            self.single_log.setPlainText(str(err))
            return

        self.single_convert_btn.setEnabled(False)
        self.studio.set_global_activity("Converting audio…", 15, "Converting")

        self._single_worker = CallableWorker(
            self.backend.convert_single,
            speaker_id=self.single_opts.speaker_spin.value(),
            input_audio_path=self.single_audio_edit.text().strip(),
            pitch=self.single_pitch_slider.value(),
            f0_file_path=self.single_opts.f0_file_edit.text().strip() or None,
            f0_method=self.single_f0_combo.currentText(),
            file_index=self.single_manual_index.text().strip(),
            auto_index=self.single_auto_index.currentText(),
            index_rate=self.single_index_rate.value(),
            filter_radius=self.single_opts.filter_slider.value(),
            resample_sr=self.single_opts.resample_slider.value(),
            rms_mix_rate=self.single_opts.rms_spin.value(),
            protect=self.single_opts.protect_spin.value(),
            output_format=self.single_format_combo.currentText(),
            options=options,
            parent=self,
        )

        def _ok(res):
            msg, out_path = res
            self.single_log.setPlainText(msg or "")
            if out_path:
                self.single_player.set_audio_path(out_path, Path(out_path).name)
                self.studio.set_global_activity("Conversion completed.", 100, "Done", tone="badgeOk")
            else:
                self.studio.set_global_activity("Conversion finished with notice.", 0, "Notice", tone="badgeWarn")
            self.single_convert_btn.setEnabled(True)

        def _err(msg: str):
            self.single_log.setPlainText(msg)
            self.studio.set_global_activity("Conversion failed.", 0, "Error", tone="badgeErr")
            self.single_convert_btn.setEnabled(True)

        self._single_worker.finished_ok.connect(_ok)
        self._single_worker.failed.connect(_err)
        self._single_worker.start()

    def run_batch_conversion(self) -> None:
        if not self.backend.initialized:
            return
        if self._batch_worker and self._batch_worker.isRunning():
            return
        try:
            options = self.batch_opts.build_options()
        except ValueError as err:
            self.batch_log.setPlainText(str(err))
            return

        files = [self.batch_list.item(i).text() for i in range(self.batch_list.count())]
        self.batch_convert_btn.setEnabled(False)
        self.studio.set_global_activity("Running batch inference…", 10, "Batch")

        self._batch_worker = GeneratorWorker(
            self.backend.convert_batch,
            speaker_id=self.batch_opts.speaker_spin.value(),
            folder_path=self.batch_dir_edit.text().strip(),
            output_folder=self.batch_out_edit.text().strip() or "InferOutput",
            audio_paths=files,
            pitch=self.batch_pitch_slider.value(),
            f0_method=self.batch_f0_combo.currentText(),
            file_index=self.batch_manual_index.text().strip(),
            auto_index=self.batch_auto_index.currentText(),
            index_rate=self.batch_index_rate.value(),
            filter_radius=self.batch_opts.filter_slider.value(),
            resample_sr=self.batch_opts.resample_slider.value(),
            rms_mix_rate=self.batch_opts.rms_spin.value(),
            protect=self.batch_opts.protect_spin.value(),
            output_format=self.batch_format_combo.currentText(),
            options=options,
            parent=self,
        )

        def _update(item):
            msg, out_path = item
            self.batch_log.setPlainText(msg or "")
            if out_path:
                self.batch_player.set_audio_path(out_path, Path(out_path).name)

        def _ok(_last):
            self.batch_convert_btn.setEnabled(True)
            self.studio.set_global_activity("Batch conversion finished.", 100, "Done", tone="badgeOk")

        def _err(msg: str):
            self.batch_log.setPlainText(msg)
            self.batch_convert_btn.setEnabled(True)
            self.studio.set_global_activity("Batch conversion failed.", 0, "Error", tone="badgeErr")

        self._batch_worker.update.connect(_update)
        self._batch_worker.finished_ok.connect(_ok)
        self._batch_worker.failed.connect(_err)
        self._batch_worker.start()

    def _browse_single_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            str(self.backend.project_root),
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.opus *.m4a *.aac *.webm *.mp4 *.mkv);;All Files (*.*)",
        )
        if path:
            self.single_audio_edit.setText(path)

    def _browse_index(self, target_edit: DropPathLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Retrieval Index",
            str(self.backend.project_root / "models"),
            "FAISS Index (*.index);;All Files (*.*)",
        )
        if path:
            target_edit.setText(path)

    def _add_batch_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Batch Audio Files",
            str(self.backend.project_root),
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.opus *.m4a *.aac);;All Files (*.*)",
        )
        existing = {self.batch_list.item(i).text() for i in range(self.batch_list.count())}
        for p in paths:
            if p not in existing:
                self.batch_list.addItem(p)

    def _remove_batch_selected(self) -> None:
        for item in self.batch_list.selectedItems():
            self.batch_list.takeItem(self.batch_list.row(item))

    def _browse_batch_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Batch Input Folder", str(self.backend.project_root))
        if folder:
            self.batch_dir_edit.setText(folder)

    def _browse_batch_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Batch Output Folder", str(self.backend.app_root))
        if folder:
            self.batch_out_edit.setText(folder)

    def _open_batch_out(self) -> None:
        raw = self.batch_out_edit.text().strip() or "InferOutput"
        p = Path(raw)
        if not p.is_absolute():
            p = self.backend.app_root / p
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(p.resolve())])

    def set_volume(self, vol: int) -> None:
        self.single_player.set_volume(vol)
        self.batch_player.set_volume(vol)

    def cleanup(self) -> None:
        self.single_microphone.cleanup()
        self.batch_microphone.cleanup()
        self.single_player.cleanup()
        self.batch_player.cleanup()
