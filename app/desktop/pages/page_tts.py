"""Sidebar Page 2: Text-to-Speech + RVC Voice Conversion."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from audio_player import WaveformAudioPlayer
from rvc_backend import RVCBackend
from theme import (
    CollapsibleSection,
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


class TTSPage(QWidget):
    """Text-to-Speech (Edge, Windows, ElevenLabs, Kokoro) + optional RVC voice conversion."""

    voice_select_requested = Signal(str)
    voice_refresh_requested = Signal()
    voice_unload_requested = Signal()

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, initial_volume: int = 80, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._catalog: list[dict] = []
        self._catalog_worker: CallableWorker | None = None
        self._kokoro_worker: GeneratorWorker | None = None
        self._gen_worker: GeneratorWorker | None = None
        self._filtering = False
        self._syncing_rvc_model = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll, _content, lay = make_scroll_tab(compact)
        outer.addWidget(scroll, 1)

        # Shared RVC Voice Model (.pth) Selector & Conversion Switch
        voice_bar = QFrame()
        voice_bar.setObjectName("voiceBar")
        vb_l = QVBoxLayout(voice_bar)
        vb_l.setContentsMargins(14, 10, 14, 10)
        vb_l.setSpacing(8)

        vb_row = QHBoxLayout()
        vb_row.setSpacing(8)
        vb_row.addWidget(make_label("Voice Model (.pth):", "subsection"))
        self.rvc_model_combo = configure_combo(QComboBox())
        self.rvc_model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.rvc_model_combo.currentTextChanged.connect(self._on_rvc_model_selected)
        vb_row.addWidget(self.rvc_model_combo, 1)

        self.rvc_refresh_btn = make_button("Refresh", self.voice_refresh_requested.emit)
        self.rvc_unload_btn = make_button("Unload VRAM", self.voice_unload_requested.emit)
        self.active_voice_badge = make_badge("No voice loaded", "badge")
        vb_row.addWidget(self.rvc_refresh_btn)
        vb_row.addWidget(self.rvc_unload_btn)
        vb_row.addWidget(self.active_voice_badge)
        vb_l.addLayout(vb_row)

        rvc_row, self.apply_rvc_sw = make_switch_row(
            "Convert with selected RVC model",
            "Apply the loaded .pth voice model to the synthesized speech",
            checked=True,
        )
        vb_l.addWidget(rvc_row)

        self.rvc_voice_error_lbl = make_label("", "muted", word_wrap=True)
        self.rvc_voice_error_lbl.setVisible(False)
        vb_l.addWidget(self.rvc_voice_error_lbl)
        lay.addWidget(voice_bar)

        # Text Input Card
        text_card, text_l = make_subcard("Text to Speak")
        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("Type text to synthesize (up to 10,000 characters)…")
        self.text_edit.setMinimumHeight(105)
        self.text_edit.setMaximumHeight(160)
        self.text_edit.textChanged.connect(self._update_char_count)
        text_l.addWidget(self.text_edit)

        txt_bar = QHBoxLayout()
        self.char_count_lbl = make_label("0 / 10,000 characters", "muted")
        txt_bar.addWidget(self.char_count_lbl)
        txt_bar.addStretch()
        txt_bar.addWidget(make_button("Import .txt…", self._import_txt))
        txt_bar.addWidget(make_button("Clear", self.text_edit.clear))
        text_l.addLayout(txt_bar)
        lay.addWidget(text_card)

        # Engine & Voice Selection Card
        eng_card, eng_l = make_subcard("Speech Engine & Source Voice")
        e_grid = QGridLayout()
        e_grid.setHorizontalSpacing(10)
        e_grid.setVerticalSpacing(6)
        e_grid.setColumnStretch(0, 1)
        e_grid.setColumnStretch(1, 1)
        e_grid.setColumnStretch(2, 1)

        e_grid.addWidget(make_label("Speech Engine", "muted"), 0, 0)
        e_grid.addWidget(make_label("Language", "muted"), 0, 1)
        e_grid.addWidget(make_label("Voice Filter", "muted"), 0, 2)

        self.engine_combo = configure_combo(QComboBox())
        self.engine_combo.addItems(
            [
                "Microsoft Edge (online)",
                "Windows voices (offline)",
                "ElevenLabs (online)",
                "Kokoro (local)",
            ]
        )
        self.engine_combo.currentTextChanged.connect(lambda _t: self._load_catalog(refresh=False))

        self.locale_combo = configure_combo(QComboBox())
        self.locale_combo.currentTextChanged.connect(self._apply_voice_filters)
        self.gender_combo = configure_combo(QComboBox())
        self.gender_combo.addItems(["Any voice", "Female", "Male"])
        self.gender_combo.currentTextChanged.connect(self._apply_voice_filters)

        e_grid.addWidget(self.engine_combo, 1, 0)
        e_grid.addWidget(self.locale_combo, 1, 1)
        e_grid.addWidget(self.gender_combo, 1, 2)
        eng_l.addLayout(e_grid)

        v_row = QHBoxLayout()
        v_row.addWidget(make_label("Source Voice:", "muted"))
        self.voice_combo = configure_combo(QComboBox())
        v_row.addWidget(self.voice_combo, 1)
        self.refresh_voices_btn = make_button("Refresh Voices", lambda: self._load_catalog(refresh=True))
        v_row.addWidget(self.refresh_voices_btn)
        eng_l.addLayout(v_row)

        # ElevenLabs sub-box
        self.eleven_box = QWidget()
        self.eleven_box.setObjectName("transparent")
        el_l = QVBoxLayout(self.eleven_box)
        el_l.setContentsMargins(0, 4, 0, 0)
        el_l.setSpacing(6)
        key_row = QHBoxLayout()
        key_row.addWidget(make_label("ElevenLabs API Key:", "muted"))
        self.eleven_key_edit = QLineEdit()
        self.eleven_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.eleven_key_edit.setPlaceholderText("xi-api-key")
        key_row.addWidget(self.eleven_key_edit, 1)
        self.show_key_btn = make_button("Show", self._toggle_key_echo)
        key_row.addWidget(self.show_key_btn)
        key_row.addWidget(make_button("Load Voices", lambda: self._load_catalog(refresh=True), "primary"))
        el_l.addLayout(key_row)

        el_row2 = QHBoxLayout()
        el_row2.addWidget(make_label("Model:", "muted"))
        self.eleven_model_combo = configure_combo(QComboBox())
        el_row2.addWidget(self.eleven_model_combo, 1)
        el_row2.addWidget(make_label("Manual Voice ID:", "muted"))
        self.eleven_manual_edit = QLineEdit()
        self.eleven_manual_edit.setPlaceholderText("Optional Voice ID")
        el_row2.addWidget(self.eleven_manual_edit, 1)
        el_l.addLayout(el_row2)
        self.eleven_box.setVisible(False)
        eng_l.addWidget(self.eleven_box)

        # Kokoro sub-box
        self.kokoro_box = QWidget()
        self.kokoro_box.setObjectName("transparent")
        kk_l = QHBoxLayout(self.kokoro_box)
        kk_l.setContentsMargins(0, 4, 0, 0)
        kk_l.addWidget(
            make_label("Kokoro runs offline on CPU (approx. 354 MB download / 528 MB installed).", "muted", word_wrap=True),
            1,
        )
        self.kokoro_btn = make_button("Download && Install Kokoro", self._install_kokoro, "primary")
        kk_l.addWidget(self.kokoro_btn)
        self.kokoro_box.setVisible(False)
        eng_l.addWidget(self.kokoro_box)
        lay.addWidget(eng_card)

        # Speech Settings
        self.speech_sec = CollapsibleSection("Speech Settings", expanded=False)
        sp_l = self.speech_sec.content_layout()
        rate_w, self.rate_slider, _ = make_slider_row("Speaking Rate Adjustment (%)", -50, 100, 0, step=5, suffix="%")
        vol_w, self.vol_slider, _ = make_slider_row("Source Volume Adjustment (%)", -80, 50, 0, step=5, suffix="%")
        self.source_pitch_w, self.source_pitch_slider, _ = make_slider_row(
            "Source Pitch Adjustment (Hz, Edge only)", -100, 100, 0, step=5, suffix=" Hz"
        )
        sp_l.addWidget(rate_w)
        sp_l.addWidget(vol_w)
        sp_l.addWidget(self.source_pitch_w)

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(make_label("Download / Output Format:", "muted"))
        self.output_format_combo = configure_combo(QComboBox())
        self.output_format_combo.addItems(["WAV", "FLAC", "MP3"])
        fmt_row.addWidget(self.output_format_combo)
        fmt_row.addStretch()
        sp_l.addLayout(fmt_row)
        lay.addWidget(self.speech_sec)

        # RVC Settings
        self.rvc_sec = CollapsibleSection("RVC Conversion Settings", expanded=False)
        rv_l = self.rvc_sec.content_layout()
        top_rvc = QGridLayout()
        top_rvc.setHorizontalSpacing(10)
        top_rvc.setVerticalSpacing(6)
        top_rvc.addWidget(make_label("Speaker ID", "muted"), 0, 0)
        top_rvc.addWidget(make_label("Pitch Extraction", "muted"), 0, 1)
        top_rvc.addWidget(make_label("RVC Output Sample Rate", "muted"), 0, 2)

        self.rvc_speaker_spin = QSpinBox()
        self.rvc_speaker_spin.setRange(0, 2333)
        self.rvc_method_combo = configure_combo(QComboBox())
        self.rvc_method_combo.addItems(["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "crepe"])
        self.rvc_sr_combo = configure_combo(QComboBox())
        self.rvc_sr_combo.addItems(["Model default", "16000", "22050", "24000", "32000", "40000", "44100", "48000"])
        top_rvc.addWidget(self.rvc_speaker_spin, 1, 0)
        top_rvc.addWidget(self.rvc_method_combo, 1, 1)
        top_rvc.addWidget(self.rvc_sr_combo, 1, 2)
        rv_l.addLayout(top_rvc)

        rvc_pitch_w, self.rvc_pitch_slider, _ = make_slider_row("RVC Pitch Shift (semitones)", -24, 24, 0, step=1)
        rv_l.addWidget(rvc_pitch_w)

        idx_r = QHBoxLayout()
        idx_r.addWidget(make_label("Voice Index:", "muted"))
        self.rvc_index_combo = configure_combo(QComboBox())
        idx_r.addWidget(self.rvc_index_combo, 1)
        rv_l.addLayout(idx_r)

        ratio_w, _, self.rvc_ratio_spin = make_double_slider_row("Index Ratio", 0.0, 1.0, 0.0, step=0.01)
        med_w, self.rvc_median_slider, _ = make_slider_row("Harvest Median Filter", 0, 7, 3, step=1)
        env_w, _, self.rvc_env_spin = make_double_slider_row("Volume Envelope Mix", 0.0, 1.0, 0.25, step=0.01)
        prot_w, _, self.rvc_prot_spin = make_double_slider_row("Consonant Protection", 0.0, 0.5, 0.33, step=0.01)
        rv_l.addWidget(ratio_w)
        rv_l.addWidget(med_w)
        rv_l.addWidget(env_w)
        rv_l.addWidget(prot_w)
        lay.addWidget(self.rvc_sec)

        # Generate Button
        self.generate_btn = make_button("Generate Speech", self.run_generate, "primary")
        self.generate_btn.setMinimumHeight(40)
        lay.addWidget(self.generate_btn)

        # Side-by-side Waveform Players
        players_row = QHBoxLayout()
        self.players_row = players_row
        players_row.setSpacing(10)
        self.source_player = WaveformAudioPlayer("TTS Source Audio", initial_volume=initial_volume)
        self.rvc_player = WaveformAudioPlayer("RVC Converted Audio", initial_volume=initial_volume)
        players_row.addWidget(self.source_player, 1)
        players_row.addWidget(self.rvc_player, 1)
        lay.addLayout(players_row)

        log_card, log_l = make_subcard("TTS & RVC Log")
        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("mono")
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(90)
        self.log_box.setMaximumHeight(140)
        log_l.addWidget(self.log_box)
        lay.addWidget(log_card)

        lay.addStretch()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Stack only when the two transport bars would force horizontal scrolling.
        needed = self.source_player.minimumSizeHint().width() + self.rvc_player.minimumSizeHint().width()
        direction = QHBoxLayout.Direction
        self.players_row.setDirection(
            direction.TopToBottom if self.width() < needed + self.players_row.spacing() + 16
            else direction.LeftToRight
        )

    def on_backend_ready(self, summary: dict) -> None:
        methods = self.backend.pitch_methods_inference()
        cur_m = self.rvc_method_combo.currentText()
        self.rvc_method_combo.clear()
        self.rvc_method_combo.addItems(methods)
        if cur_m in methods:
            self.rvc_method_combo.setCurrentText(cur_m)

        catalog, locales, eleven_models = self.backend.tts_default_catalog()
        self._catalog = catalog
        self._filtering = True
        try:
            self.locale_combo.clear()
            self.locale_combo.addItems(locales)
            self.eleven_model_combo.clear()
            self.eleven_model_combo.addItems(eleven_models)
        finally:
            self._filtering = False
        self._apply_voice_filters()
        if self.voice_combo.findText("it-IT-ElsaNeural") >= 0:
            self.voice_combo.setCurrentText("it-IT-ElsaNeural")
        self.set_models(summary.get("models") or [], self.backend.loaded_voice or "")
        self.refresh_indexes(summary.get("indexes"))

    def refresh_indexes(self, indexes=None) -> None:
        if not self.backend.initialized:
            return
        if not isinstance(indexes, (list, tuple)):
            _, indexes = self.backend.list_models_and_indexes()
        cur = self.rvc_index_combo.currentText()
        self.rvc_index_combo.clear()
        self.rvc_index_combo.addItem("")
        self.rvc_index_combo.addItems(indexes)
        if cur in indexes:
            self.rvc_index_combo.setCurrentText(cur)

    def set_models(self, models: list[str], selected: str = "") -> None:
        prev = self.rvc_model_combo.currentText()
        self._syncing_rvc_model = True
        self.rvc_model_combo.blockSignals(True)
        try:
            self.rvc_model_combo.clear()
            self.rvc_model_combo.addItems(models)
            if selected and selected in models:
                self.rvc_model_combo.setCurrentText(selected)
            elif prev and prev in models:
                self.rvc_model_combo.setCurrentText(prev)
            else:
                self.rvc_model_combo.setCurrentIndex(-1)
        finally:
            self.rvc_model_combo.blockSignals(False)
            self._syncing_rvc_model = False

    def _on_rvc_model_selected(self, sid: str) -> None:
        if self._syncing_rvc_model or not self.backend.initialized or not sid:
            return
        self.voice_select_requested.emit(sid)

    def set_voice_loading(self, loading: bool, sid: str = "") -> None:
        enabled = not loading
        self.rvc_model_combo.setEnabled(enabled)
        self.rvc_refresh_btn.setEnabled(enabled)
        self.rvc_unload_btn.setEnabled(enabled)
        if loading:
            set_badge(self.active_voice_badge, "Loading…" if sid else "Unloading…", "badgeWarn")
            self.rvc_voice_error_lbl.setVisible(False)

    def sync_voice_info(self, info: dict) -> None:
        self.rvc_model_combo.setEnabled(True)
        self.rvc_refresh_btn.setEnabled(True)
        self.rvc_unload_btn.setEnabled(True)

        sid = info.get("sid", "")
        loaded = bool(info.get("loaded") and sid)
        self._syncing_rvc_model = True
        self.rvc_model_combo.blockSignals(True)
        try:
            if loaded:
                if self.rvc_model_combo.findText(sid) < 0:
                    self.rvc_model_combo.addItem(sid)
                self.rvc_model_combo.setCurrentText(sid)
            elif not info.get("error"):
                self.rvc_model_combo.setCurrentIndex(-1)
        finally:
            self.rvc_model_combo.blockSignals(False)
            self._syncing_rvc_model = False

        if info.get("error"):
            set_badge(self.active_voice_badge, "Load failed", "badgeErr")
            self.rvc_voice_error_lbl.setText(str(info["error"]))
            self.rvc_voice_error_lbl.setVisible(True)
        elif loaded:
            sr_k = f"{info['tgt_sr'] // 1000}k" if info.get("tgt_sr") else ""
            f0_tag = "F0" if info.get("if_f0") else "No-F0"
            set_badge(
                self.active_voice_badge,
                f"{sr_k} · {info.get('version', 'v2')} · {f0_tag} · {info.get('vocoder', 'HiFi-GAN')}",
                "badgeOk",
            )
            self.rvc_voice_error_lbl.setVisible(False)
            self.rvc_speaker_spin.setMaximum(max(0, int(info.get("max_spk", 0))))
        else:
            set_badge(self.active_voice_badge, "No voice loaded", "badge")
            self.rvc_voice_error_lbl.setVisible(False)

        matched = info.get("matched_index", "")
        if matched and self.rvc_index_combo.findText(matched) >= 0:
            self.rvc_index_combo.setCurrentText(matched)
        elif not matched and self.rvc_index_combo.count() > 0:
            self.rvc_index_combo.setCurrentIndex(0)

    def _update_char_count(self) -> None:
        n = len(self.text_edit.toPlainText())
        self.char_count_lbl.setText(f"{n:,} / 10,000 characters")

    def _import_txt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import UTF-8 Text File", str(self.backend.project_root), "Text Files (*.txt);;All Files (*.*)")
        if not path:
            return
        try:
            raw = Path(path).read_bytes()
            if len(raw) > 40004:
                raise ValueError("Text exceeds the 10,000 character limit.")
            txt = raw.decode("utf-8-sig")
            if len(txt) > 10000:
                raise ValueError("Text exceeds the 10,000 character limit.")
            self.text_edit.setPlainText(txt)
            self.log_box.setPlainText(f"Loaded {len(txt):,} characters from {Path(path).name}.")
        except (OSError, UnicodeError, ValueError) as exc:
            self.log_box.setPlainText(str(exc))

    def _toggle_key_echo(self) -> None:
        hidden = self.eleven_key_edit.echoMode() == QLineEdit.EchoMode.Password
        self.eleven_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if hidden else QLineEdit.EchoMode.Password)
        self.show_key_btn.setText("Hide" if hidden else "Show")

    def _load_catalog(self, refresh: bool = False) -> None:
        if not self.backend.initialized:
            return
        if self._catalog_worker and self._catalog_worker.isRunning():
            return
        engine = self.engine_combo.currentText()
        api_key = self.eleven_key_edit.text().strip()
        self.refresh_voices_btn.setEnabled(False)
        self.log_box.setPlainText(f"Loading voices for {engine}…")

        self._catalog_worker = CallableWorker(self.backend.tts_load_catalog, engine, refresh, api_key, parent=self)

        def _ok(res: dict):
            self._catalog = res["catalog"]
            self._filtering = True
            try:
                cur_loc = self.locale_combo.currentText()
                self.locale_combo.clear()
                self.locale_combo.addItems(res["locales"])
                if cur_loc in res["locales"]:
                    self.locale_combo.setCurrentText(cur_loc)

                cur_gen = self.gender_combo.currentText()
                self.gender_combo.clear()
                self.gender_combo.addItems(res["genders"])
                if cur_gen in res["genders"]:
                    self.gender_combo.setCurrentText(cur_gen)
            finally:
                self._filtering = False
            self._apply_voice_filters()
            self.source_pitch_w.setVisible(res["is_edge"])
            self.eleven_box.setVisible(res["is_elevenlabs"])
            self.kokoro_box.setVisible(res["is_kokoro"])
            self.speech_sec.setVisible(not res["is_elevenlabs"])
            self.log_box.setPlainText(res["message"])
            self.refresh_voices_btn.setEnabled(True)

        def _err(msg: str):
            self.log_box.setPlainText(msg)
            self.refresh_voices_btn.setEnabled(True)

        self._catalog_worker.finished_ok.connect(_ok)
        self._catalog_worker.failed.connect(_err)
        self._catalog_worker.start()

    def _apply_voice_filters(self, *_args) -> None:
        if self._filtering or not self.backend.initialized:
            return
        cur = self.voice_combo.currentText()
        choices = self.backend.tts_voice_choices(
            self._catalog,
            self.locale_combo.currentText() or "All languages",
            self.gender_combo.currentText() or "Any voice",
        )
        self.voice_combo.clear()
        self.voice_combo.addItems(choices)
        if cur in choices:
            self.voice_combo.setCurrentText(cur)

    def _install_kokoro(self) -> None:
        if self._kokoro_worker and self._kokoro_worker.isRunning():
            return
        self.kokoro_btn.setEnabled(False)
        self.studio.set_global_activity("Installing Kokoro TTS…", 10, "Installing")
        self._kokoro_worker = GeneratorWorker(self.backend.tts_install_kokoro, parent=self)

        def _upd(msg):
            self.log_box.setPlainText(str(msg))

        def _ok(_last):
            self.kokoro_btn.setEnabled(True)
            self.studio.set_global_activity("Kokoro setup finished.", 100, "Ready", tone="badgeOk")

        def _err(msg):
            self.log_box.setPlainText(f"Kokoro installation failed: {msg}")
            self.kokoro_btn.setEnabled(True)
            self.studio.set_global_activity("Kokoro install failed.", 0, "Error", tone="badgeErr")

        self._kokoro_worker.update.connect(_upd)
        self._kokoro_worker.progress.connect(lambda p: self.studio.set_progress(p))
        self._kokoro_worker.finished_ok.connect(_ok)
        self._kokoro_worker.failed.connect(_err)
        self._kokoro_worker.start()

    def run_generate(self) -> None:
        if not self.backend.initialized:
            return
        if self._gen_worker and self._gen_worker.isRunning():
            return
        self.generate_btn.setEnabled(False)
        self.studio.set_global_activity("Generating speech…", 20, "TTS")
        self._gen_worker = GeneratorWorker(
            self.backend.tts_generate,
            text=self.text_edit.toPlainText(),
            engine=self.engine_combo.currentText(),
            voice=self.voice_combo.currentText(),
            rate=self.rate_slider.value(),
            volume=self.vol_slider.value(),
            source_pitch=self.source_pitch_slider.value(),
            apply_rvc=self.apply_rvc_sw.isChecked(),
            output_format=self.output_format_combo.currentText(),
            api_key=self.eleven_key_edit.text().strip(),
            eleven_model=self.eleven_model_combo.currentText(),
            manual_voice=self.eleven_manual_edit.text().strip(),
            catalog=self._catalog,
            speaker=self.rvc_speaker_spin.value(),
            rvc_pitch=self.rvc_pitch_slider.value(),
            f0_method=self.rvc_method_combo.currentText(),
            index_path=self.rvc_index_combo.currentText(),
            index_ratio=self.rvc_ratio_spin.value(),
            filter_radius=self.rvc_median_slider.value(),
            sample_rate_str=self.rvc_sr_combo.currentText(),
            rms_mix=self.rvc_env_spin.value(),
            protect=self.rvc_prot_spin.value(),
            parent=self,
        )

        def _upd(item):
            status, src, conv, download = item
            self.log_box.setPlainText(str(status))
            if src:
                self.source_player.set_audio_path(src, "TTS Source Audio")
            if conv:
                target = download if download and Path(download).is_file() else conv
                self.rvc_player.set_audio_path(target, "RVC Converted Audio")

        def _ok(_last):
            self.generate_btn.setEnabled(True)
            self.studio.set_global_activity("TTS finished.", 100, "Done", tone="badgeOk")

        def _err(msg: str):
            self.log_box.setPlainText(msg)
            self.generate_btn.setEnabled(True)
            self.studio.set_global_activity("TTS failed.", 0, "Error", tone="badgeErr")

        self._gen_worker.update.connect(_upd)
        self._gen_worker.finished_ok.connect(_ok)
        self._gen_worker.failed.connect(_err)
        self._gen_worker.start()

    def set_volume(self, vol: int) -> None:
        self.source_player.set_volume(vol)
        self.rvc_player.set_volume(vol)

    def cleanup(self) -> None:
        self.source_player.cleanup()
        self.rvc_player.cleanup()
