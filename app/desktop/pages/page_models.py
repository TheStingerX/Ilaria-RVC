"""Voice model import, download, inspection, merging, conversion and export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from rvc_backend import RVCBackend
from theme import (
    CollapsibleSection,
    FluidMarkdownPanel,
    configure_combo,
    make_button,
    make_label,
    make_scroll_tab,
    make_slider_row,
    make_subcard,
    studio_icon,
)
from workers import GeneratorWorker, CallableWorker


class WeightFileList(QListWidget):
    """Share local file handling between the converter and voice model importer."""

    suffixes = {".pth", ".safetensors", ".onnx"}

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setMinimumHeight(70)
        self.setMaximumHeight(110)
        self.setToolTip("Drop one or more .pth, .safetensors, or .onnx files.")

    def paths(self):
        return [self.item(i).text() for i in range(self.count())]

    def add_paths(self, paths):
        existing = {os.path.normcase(path) for path in self.paths()}
        selected = []
        for path in paths:
            key = os.path.normcase(path)
            if Path(path).suffix.lower() in self.suffixes and key not in existing:
                selected.append(path)
                existing.add(key)
        self.addItems(selected)

    def _dropped_paths(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in self.suffixes:
                yield url.toLocalFile()

    def _highlight(self, active):
        if self.property("dragging") != active:
            self.setProperty("dragging", active)
            self.style().unpolish(self)
            self.style().polish(self)
            self.viewport().update()

    def dragEnterEvent(self, event):
        if not any(self._dropped_paths(event)):
            event.ignore()
            return
        self._highlight(True)
        self.dragMoveEvent(event)

    def dragMoveEvent(self, event):
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragLeaveEvent(self, event):
        self._highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._highlight(False)
        self.add_paths(self._dropped_paths(event))
        self.dragMoveEvent(event)


class ImportFileList(WeightFileList):
    suffixes = {".pth", ".index", ".zip"}
    browse_requested = Signal()

    def __init__(self, compact):
        super().__init__()
        self.setObjectName("modelDrop")
        self.setMinimumHeight(130 if compact else 170)
        self.setMaximumHeight(210)
        self.setToolTip("Drop voice models, matching indexes or ZIP files here.")
        self.setAccessibleName("Local voice model files")
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.hint = QWidget()
        self.hint.setObjectName("transparent")
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        message = QVBoxLayout(self.hint)
        message.setSpacing(5)
        icon = make_label("")
        icon.setPixmap(studio_icon("upload", size=32).pixmap(32, 32))
        for widget in (icon, make_label("Drop files here or click to browse", "dropTitle"),
                       make_label("Voice models (.pth)   ·   Indexes (.index)   ·   ZIP archives", "muted")):
            message.addWidget(widget, alignment=Qt.AlignmentFlag.AlignCenter)
        overlay = QVBoxLayout(self.viewport())
        overlay.setContentsMargins(0, 0, 0, 0)
        overlay.addWidget(self.hint, alignment=Qt.AlignmentFlag.AlignCenter)
        self.model().rowsInserted.connect(self._sync_hint)
        self.model().modelReset.connect(self._sync_hint)
        self._sync_hint()

    def _sync_hint(self):
        self.hint.setVisible(self.count() == 0)
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor if self.count() else Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if (not self.count() and event.button() == Qt.MouseButton.LeftButton
                and self.viewport().rect().contains(event.position().toPoint())):
            self.browse_requested.emit()


class ModelsPage(QWidget):
    """Voice model management: import, download, inspect, merge, convert & export."""

    models_changed = Signal()

    def __init__(self, backend: RVCBackend, studio, compact: bool = False, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.studio = studio
        self._worker: GeneratorWorker | None = None
        self._call_worker: CallableWorker | None = None
        self._converted_path: str | None = None
        self._export_zip_path: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_import_download_tab(compact)
        self._build_info_tab(compact)
        self._build_merge_tab(compact)
        self._build_convert_export_tab(compact)

    def _build_import_download_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        # Import Local Models
        imp_card, imp_l = make_subcard()
        imp_l.addWidget(make_label("Import Local Models", "section"))
        self.imp_list = ImportFileList(compact)
        self.imp_list.browse_requested.connect(self._pick_import_files)
        imp_l.addWidget(self.imp_list)
        ib = QHBoxLayout()
        ib.addWidget(make_button("Add Model Files…", self._pick_import_files))
        self.imp_clear = make_button("Clear", self.imp_list.clear)
        ib.addWidget(self.imp_clear)
        ib.addStretch()
        self.imp_btn = make_button("Import Model Files", self._run_local_import, "primary")
        ib.addWidget(self.imp_btn)
        imp_l.addLayout(ib)
        self.imp_log = make_label("", "muted", word_wrap=True)
        self.imp_log.hide()
        imp_l.addWidget(self.imp_log)
        self.imp_list.model().rowsInserted.connect(self._sync_import_buttons)
        self.imp_list.model().modelReset.connect(self._sync_import_buttons)
        lay.addWidget(imp_card)

        # Download Voice Models
        dl_card, dl_l = make_subcard()
        dl_l.addWidget(make_label("Download Voice Models", "section"))
        dl_l.addWidget(make_label("Paste a public link from Hugging Face, Google Drive or MEGA.", "muted"))
        dl_row = QHBoxLayout()
        self.dl_url_edit = QLineEdit()
        self.dl_url_edit.setPlaceholderText("https://")
        self.dl_url_edit.setAccessibleName("Voice model link")
        self.dl_url_edit.textChanged.connect(self._sync_import_buttons)
        dl_row.addWidget(self.dl_url_edit, 1)
        self.dl_btn = make_button("Download && Install", self._run_voice_download, "primary")
        dl_row.addWidget(self.dl_btn)
        dl_l.addLayout(dl_row)
        self.dl_log = make_label("", "muted", word_wrap=True)
        self.dl_log.hide()
        dl_l.addWidget(self.dl_log)
        lay.addWidget(dl_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Import && Download")
        self._sync_import_buttons()

    def _sync_import_buttons(self):
        available = self.backend.initialized and not (self._worker and self._worker.isRunning())
        count = self.imp_list.count()
        self.imp_clear.setEnabled(bool(count))
        self.imp_btn.setEnabled(bool(available and count))
        self.dl_btn.setEnabled(bool(available and self.dl_url_edit.text().strip()))
        self.imp_btn.setText(f"Import {count} Files" if count > 1 else "Import Model Files")

    def _build_info_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        top_card, top_l = make_subcard("Model Information Inspector")
        row = QHBoxLayout()
        row.addWidget(make_label("Voice Model:", "muted"))
        self.info_model_combo = configure_combo(QComboBox())
        self.info_model_combo.currentTextChanged.connect(self._on_info_model_changed)
        row.addWidget(self.info_model_combo, 1)
        row.addWidget(make_button("Refresh", self.refresh_model_lists))
        self.info_btn = make_button("Read Model Information", self._run_inspect_model, "primary")
        row.addWidget(self.info_btn)
        top_l.addLayout(row)
        self.info_status = make_label(
            "Select a Voice Model to inspect its architecture, metadata, and indexes.",
            "muted",
            word_wrap=True,
        )
        top_l.addWidget(self.info_status)
        lay.addWidget(top_card)

        sum_card, sum_l = make_subcard("Summary")
        self.info_summary = FluidMarkdownPanel(
            "Select a Voice Model above to inspect its architecture, metadata, and matching indexes."
        )
        sum_l.addWidget(self.info_summary)
        lay.addWidget(sum_card)

        meta_sec = CollapsibleSection("Saved Metadata JSON", expanded=False)
        meta_bar = QHBoxLayout()
        meta_bar.addStretch()
        meta_bar.addWidget(make_button("Copy JSON", self._copy_metadata_json, "chip"))
        meta_sec.content_layout().addLayout(meta_bar)
        self.info_meta_box = QPlainTextEdit()
        self.info_meta_box.setObjectName("mono")
        self.info_meta_box.setReadOnly(True)
        self.info_meta_box.setMinimumHeight(220)
        meta_sec.content_layout().addWidget(self.info_meta_box)
        lay.addWidget(meta_sec)

        ten_sec = CollapsibleSection("Stored Tensors", expanded=False)
        self.info_tensors_view = FluidMarkdownPanel(
            "Inspect a voice model to view its stored tensors.",
            table_threshold=25,
        )
        ten_sec.content_layout().addWidget(self.info_tensors_view)
        lay.addWidget(ten_sec)

        lay.addStretch()
        self.tabs.addTab(scroll, "Model Info")

    def _build_merge_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        mg_card, mg_l = make_subcard("Blend Two Voice Models (.pth)")
        mg_l.addWidget(
            make_label(
                "Interpolates compatible inference .pth weights on CPU in FP32. Originals remain untouched.",
                "muted",
                word_wrap=True,
            )
        )
        m_grid = QGridLayout()
        m_grid.setHorizontalSpacing(10)
        m_grid.setVerticalSpacing(6)
        m_grid.addWidget(make_label("Model A", "muted"), 0, 0)
        m_grid.addWidget(make_label("Model B", "muted"), 0, 1)
        self.merge_a_combo = configure_combo(QComboBox())
        self.merge_b_combo = configure_combo(QComboBox())
        m_grid.addWidget(self.merge_a_combo, 1, 0)
        m_grid.addWidget(self.merge_b_combo, 1, 1)
        mg_l.addLayout(m_grid)

        ratio_w, self.merge_ratio_slider, _ = make_slider_row("Model A contribution (%)", 0, 100, 50, step=1, suffix="%")
        self.merge_ratio_slider.valueChanged.connect(
            lambda v: self.merge_blend_lbl.setText(f"Blend: Model A {v}% + Model B {100 - v}%")
        )
        mg_l.addWidget(ratio_w)
        self.merge_blend_lbl = make_label("Blend: Model A 50% + Model B 50%", "strong")
        mg_l.addWidget(self.merge_blend_lbl)

        o_grid = QGridLayout()
        o_grid.setHorizontalSpacing(10)
        o_grid.setVerticalSpacing(6)
        o_grid.addWidget(make_label("Sample Rate Check", "muted"), 0, 0)
        o_grid.addWidget(make_label("Output Precision", "muted"), 0, 1)
        self.merge_sr_combo = configure_combo(QComboBox())
        self.merge_sr_combo.addItems(["Auto (from models)", "32k", "40k", "48k"])
        self.merge_prec_combo = configure_combo(QComboBox())
        self.merge_prec_combo.addItems(["FP16", "FP32"])
        o_grid.addWidget(self.merge_sr_combo, 1, 0)
        o_grid.addWidget(self.merge_prec_combo, 1, 1)
        mg_l.addLayout(o_grid)

        n_grid = QGridLayout()
        n_grid.setHorizontalSpacing(10)
        n_grid.setVerticalSpacing(6)
        n_grid.addWidget(make_label("New Model Name (required)", "muted"), 0, 0)
        n_grid.addWidget(make_label("Model Notes (optional)", "muted"), 0, 1)
        self.merge_name_edit = QLineEdit()
        self.merge_name_edit.setPlaceholderText("merged_voice")
        self.merge_notes_edit = QLineEdit()
        self.merge_notes_edit.setPlaceholderText("Describe this voice blend")
        n_grid.addWidget(self.merge_name_edit, 1, 0)
        n_grid.addWidget(self.merge_notes_edit, 1, 1)
        mg_l.addLayout(n_grid)

        btn_row = QHBoxLayout()
        btn_row.addWidget(make_button("Refresh Model List", self.refresh_model_lists))
        self.merge_check_btn = make_button("Check Compatibility", self._run_merge_check)
        self.merge_go_btn = make_button("Merge && Save Model", self._run_merge_save, "primary")
        btn_row.addWidget(self.merge_check_btn)
        btn_row.addWidget(self.merge_go_btn)
        mg_l.addLayout(btn_row)

        self.merge_log = QPlainTextEdit()
        self.merge_log.setObjectName("mono")
        self.merge_log.setReadOnly(True)
        self.merge_log.setMinimumHeight(120)
        mg_l.addWidget(self.merge_log)
        lay.addWidget(mg_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Merge Models")

    def _build_convert_export_tab(self, compact: bool) -> None:
        scroll, _content, lay = make_scroll_tab(compact)

        # Weight Converter
        wc_card, wc_l = make_subcard("Convert Model Weights (.pth / .safetensors / .onnx)")
        wc_row1 = QHBoxLayout()
        wc_row1.addWidget(make_label("Installed Voice Model:", "muted"))
        self.wc_model_combo = configure_combo(QComboBox())
        wc_row1.addWidget(self.wc_model_combo, 1)
        wc_row1.addWidget(make_button("Refresh", self.refresh_model_lists))
        wc_l.addLayout(wc_row1)

        wc_row2 = QHBoxLayout()
        wc_row2.addWidget(make_label("Or local files", "muted"))
        wc_row2.addStretch()
        self.wc_files = WeightFileList()
        wc_row2.addWidget(make_button("Browse files…", self._browse_wc_files))
        wc_row2.addWidget(make_button("Clear", self.wc_files.clear))
        wc_l.addLayout(wc_row2)
        wc_l.addWidget(self.wc_files)

        wc_row3 = QHBoxLayout()
        wc_row3.addWidget(make_label("Output Format:", "muted"))
        self.wc_format_combo = configure_combo(QComboBox())
        self.wc_format_combo.addItems(["Auto", "PTH", "Safetensors", "ONNX"])
        wc_row3.addWidget(self.wc_format_combo)
        wc_row3.addStretch()
        self.wc_convert_btn = make_button("Convert Weights", self._run_convert_weights, "primary")
        self.wc_save_btn = make_button("Save Converted File…", self._save_converted_file)
        self.wc_save_btn.setEnabled(False)
        self.wc_move_btn = make_button("Move to models/", self._move_converted_to_models)
        self.wc_move_btn.setEnabled(False)
        wc_row3.addWidget(self.wc_convert_btn)
        wc_row3.addWidget(self.wc_save_btn)
        wc_row3.addWidget(self.wc_move_btn)
        wc_l.addLayout(wc_row3)
        wc_results_row = QHBoxLayout()
        wc_results_row.addWidget(make_label("Converted file", "muted"))
        self.wc_results = configure_combo(QComboBox())
        self.wc_results.currentIndexChanged.connect(self._select_converted_file)
        wc_results_row.addWidget(self.wc_results, 1)
        wc_l.addLayout(wc_results_row)

        self.wc_log = make_label("", "muted", word_wrap=True)
        wc_l.addWidget(self.wc_log)
        lay.addWidget(wc_card)

        # Export Model ZIP
        ex_card, ex_l = make_subcard("Export Shareable Model ZIP")
        ex_row1 = QHBoxLayout()
        ex_row1.addWidget(make_label("Voice Model:", "muted"))
        self.ex_model_combo = configure_combo(QComboBox())
        self.ex_model_combo.currentTextChanged.connect(self._on_export_model_changed)
        ex_row1.addWidget(self.ex_model_combo, 1)
        ex_row1.addWidget(make_button("Refresh", self.refresh_model_lists))
        ex_l.addLayout(ex_row1)

        ex_row2 = QHBoxLayout()
        ex_row2.addWidget(make_label("Index (optional):", "muted"))
        self.ex_index_combo = configure_combo(QComboBox())
        ex_row2.addWidget(self.ex_index_combo, 1)
        ex_l.addLayout(ex_row2)

        ex_row3 = QHBoxLayout()
        self.ex_create_btn = make_button("Create Model ZIP", self._run_export_zip, "primary")
        self.ex_save_btn = make_button("Save ZIP As…", self._save_export_zip)
        self.ex_save_btn.setEnabled(False)
        self.ex_explorer_btn = make_button("Show in Explorer", self._open_export_explorer)
        self.ex_explorer_btn.setEnabled(False)
        ex_row3.addWidget(self.ex_create_btn)
        ex_row3.addWidget(self.ex_save_btn)
        ex_row3.addWidget(self.ex_explorer_btn)
        ex_row3.addStretch()
        ex_l.addLayout(ex_row3)

        self.ex_log = make_label("", "muted", word_wrap=True)
        ex_l.addWidget(self.ex_log)
        lay.addWidget(ex_card)

        lay.addStretch()
        self.tabs.addTab(scroll, "Convert && Export")

    def on_backend_ready(self, summary: dict) -> None:
        self._sync_import_buttons()
        self.refresh_model_lists(summary.get("models"), summary.get("indexes"))

    def refresh_model_lists(self, models=None, indexes=None) -> None:
        if not self.backend.initialized:
            return
        if not isinstance(models, (list, tuple)) or not isinstance(indexes, (list, tuple)):
            models, indexes = self.backend.list_models_and_indexes()

        for cb, with_empty in (
            (self.info_model_combo, True),
            (self.merge_a_combo, True),
            (self.merge_b_combo, True),
            (self.wc_model_combo, True),
        ):
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            if with_empty:
                cb.addItem("")
            cb.addItems(models)
            if cur in models:
                cb.setCurrentText(cur)
            cb.blockSignals(False)

        ex_models, _, ex_indexes, matched_idx = self.backend.export_choices(self.ex_model_combo.currentText() or None)
        cur_ex = self.ex_model_combo.currentText()
        self.ex_model_combo.blockSignals(True)
        self.ex_model_combo.clear()
        self.ex_model_combo.addItem("")
        self.ex_model_combo.addItems(ex_models)
        if cur_ex in ex_models:
            self.ex_model_combo.setCurrentText(cur_ex)
        self.ex_model_combo.blockSignals(False)

        self.ex_index_combo.clear()
        self.ex_index_combo.addItem("")
        self.ex_index_combo.addItems(ex_indexes)
        if matched_idx and matched_idx in ex_indexes:
            self.ex_index_combo.setCurrentText(matched_idx)

    def _on_export_model_changed(self, model_name: str) -> None:
        if not self.backend.initialized:
            return
        _, _, ex_indexes, matched_idx = self.backend.export_choices(model_name or None)
        self.ex_index_combo.clear()
        self.ex_index_combo.addItem("")
        self.ex_index_combo.addItems(ex_indexes)
        if matched_idx and matched_idx in ex_indexes:
            self.ex_index_combo.setCurrentText(matched_idx)

    def _on_info_model_changed(self, model: str) -> None:
        if (
            not self.backend.initialized
            or getattr(self.studio, "_smoke_test", False)
            or not model.strip()
        ):
            return
        self._run_inspect_model()

    def _copy_metadata_json(self) -> None:
        txt = self.info_meta_box.toPlainText()
        if txt:
            QApplication.clipboard().setText(txt)

    def _run_gen(self, fn, args, on_update, on_done_extra=None) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.studio.set_global_activity("Working on model task…", 0, "Models")
        self._worker = GeneratorWorker(fn, *args, parent=self)
        self._worker.update.connect(on_update)
        self._worker.progress.connect(self.studio.set_progress)

        def _done(last):
            self.studio.set_global_activity("Model task finished.", 100, "Done", tone="badgeOk")
            if on_done_extra:
                on_done_extra(last)

        def _err(msg):
            on_update(f"Error: {msg}")
            self.studio.set_global_activity("Model task failed.", 0, "Error", tone="badgeErr")

        self._worker.finished_ok.connect(_done)
        self._worker.failed.connect(_err)
        self._worker.finished.connect(self._sync_import_buttons)
        self._worker.start()
        self._sync_import_buttons()

    def _pick_import_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Model Files",
            str(self.backend.project_root),
            "Model Files (*.zip *.pth *.index);;All Files (*.*)",
        )
        self.imp_list.add_paths(paths)

    def _run_local_import(self) -> None:
        self.imp_log.show()
        self._run_gen(
            self.backend.import_local_models,
            (self.imp_list.paths(),),
            lambda msg: self.imp_log.setText(str(msg)),
            lambda _last: (self.refresh_model_lists(), self.models_changed.emit()),
        )

    def _run_voice_download(self) -> None:
        self.dl_log.show()
        self._run_gen(
            self.backend.download_voice_models,
            (self.dl_url_edit.text().strip(),),
            lambda msg: self.dl_log.setText(str(msg)),
            lambda _last: (self.refresh_model_lists(), self.models_changed.emit()),
        )

    def _run_inspect_model(self) -> None:
        model = self.info_model_combo.currentText().strip()
        if not model:
            self.info_status.setText("Select a Voice Model first.")
            return

        def _upd(item):
            if not isinstance(item, tuple):
                self.info_status.setText(str(item))
                return
            status, summary_md, metadata, tensors_md = item
            self.info_status.setText(str(status))
            if summary_md:
                self.info_summary.set_markdown(summary_md)
            if metadata:
                self.info_meta_box.setPlainText(json.dumps(metadata, indent=2, ensure_ascii=False))
            if tensors_md:
                self.info_tensors_view.set_markdown(tensors_md)

        self._run_gen(self.backend.inspect_voice_model, (model,), _upd)

    def _run_merge_check(self) -> None:
        self._run_gen(
            self.backend.inspect_merge_models,
            (self.merge_a_combo.currentText(), self.merge_b_combo.currentText()),
            lambda msg: self.merge_log.setPlainText(str(msg)),
        )

    def _run_merge_save(self) -> None:
        self._run_gen(
            self.backend.merge_voice_models,
            (
                self.merge_a_combo.currentText(),
                self.merge_b_combo.currentText(),
                self.merge_ratio_slider.value(),
                self.merge_sr_combo.currentText(),
                self.merge_name_edit.text().strip(),
                self.merge_notes_edit.text(),
                self.merge_prec_combo.currentText(),
            ),
            lambda msg: self.merge_log.setPlainText(str(msg)),
            lambda _last: (self.refresh_model_lists(), self.models_changed.emit()),
        )

    def _browse_wc_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Model Weights",
            str(self.backend.project_root),
            "Model Weights (*.pth *.safetensors *.onnx)",
        )
        self.wc_files.add_paths(paths)

    def _convert_weight_batch(self, paths, output_format):
        succeeded = 0
        failures = []
        for index, path in enumerate(paths, 1):
            name = Path(path).name
            result = None
            try:
                for status, result in self.backend.convert_model_weights(path, output_format):
                    yield f"[{index}/{len(paths)}] {name}: {status}", result
                if result:
                    succeeded += 1
                else:
                    failures.append(f"{name}: {status}")
            except Exception as error:
                failures.append(f"{name}: {error}")
        summary = f"Converted {succeeded}/{len(paths)} files."
        if failures:
            summary += "\n" + "\n".join(failures)
        yield summary, None

    def _select_converted_file(self, _index=None) -> None:
        self._converted_path = self.wc_results.currentData()
        self.wc_save_btn.setEnabled(bool(self._converted_path))
        movable_paths = self._movable_converted_paths()
        self.wc_move_btn.setEnabled(bool(movable_paths))
        self.wc_move_btn.setText("Move all to models/" if len(movable_paths) > 1 else "Move to models/")
        multiple = self.wc_results.count() > 1
        self.wc_save_btn.setText("Save All Converted Files…" if multiple else "Save Converted File…")

    def _run_convert_weights(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        paths = self.wc_files.paths()
        installed = self.wc_model_combo.currentText() or None
        if paths and installed:
            self.wc_log.setText("Clear the installed voice model selection to convert local files.")
            return
        self.wc_results.clear()
        self._select_converted_file()

        def _upd(item):
            if not isinstance(item, tuple):
                self.wc_log.setText(str(item))
                return
            status, out_path = item
            self.wc_log.setText(str(status))
            if out_path:
                self.wc_results.addItem(Path(out_path).name, str(out_path))
                self._select_converted_file()

        output_format = self.wc_format_combo.currentText()
        if paths:
            self._run_gen(self._convert_weight_batch, (paths, output_format), _upd)
        else:
            self._run_gen(self.backend.convert_model_weights, (None, output_format, installed), _upd)

    def _save_all_converted_files(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Save Converted Weights", str(Path.home() / "Downloads"))
        if not directory:
            return
        saved = 0
        failures = []
        for index in range(self.wc_results.count()):
            source = Path(self.wc_results.itemData(index))
            target = Path(directory) / source.name
            try:
                with source.open("rb") as src:
                    copy_number = 1
                    while True:
                        try:
                            dst = target.open("xb")
                            break
                        except FileExistsError:
                            copy_number += 1
                            target = Path(directory) / f"{source.stem} ({copy_number}){source.suffix}"
                    try:
                        with dst:
                            shutil.copyfileobj(src, dst)
                    except OSError:
                        target.unlink(missing_ok=True)
                        raise
                saved += 1
            except OSError as error:
                failures.append(f"{source.name}: {error}")
        self.wc_log.setText("\n".join([f"Saved {saved}/{self.wc_results.count()} files.", *failures]))

    def _save_converted_file(self) -> None:
        if self.wc_results.count() > 1:
            self._save_all_converted_files()
            return
        if not self._converted_path or not Path(self._converted_path).is_file():
            return
        src = Path(self._converted_path)
        dest, _ = QFileDialog.getSaveFileName(self, "Save Converted Weights", str(Path.home() / "Downloads" / src.name))
        if dest:
            shutil.copy2(src, dest)
            self.wc_log.setText(f"Saved copy to {dest}")

    def _movable_converted_paths(self):
        paths = (Path(self.wc_results.itemData(i)) for i in range(self.wc_results.count()))
        return [str(path) for path in paths if path.suffix.lower() in {".pth", ".onnx", ".safetensors"} and path.is_file()]

    def _install_converted_files(self, paths):
        moved = []
        messages = []
        for path in paths:
            try:
                status = self.backend.install_converted_model(path)
                if status.startswith("Moved to models:"):
                    moved.append(path)
                messages.append(f"{Path(path).name}: {status}")
            except Exception as error:
                messages.append(f"{Path(path).name}: {error}")
        return moved, "\n".join([f"Moved {len(moved)}/{len(paths)} files.", *messages])

    def _move_converted_to_models(self) -> None:
        if (self._call_worker and self._call_worker.isRunning()) or (self._worker and self._worker.isRunning()):
            return
        paths = self._movable_converted_paths()
        if not paths:
            return

        def update(result):
            moved, message = result
            for index in reversed(range(self.wc_results.count())):
                if self.wc_results.itemData(index) in moved:
                    self.wc_results.removeItem(index)
            self._select_converted_file()
            self.wc_log.setText(message)
            if moved:
                self.refresh_model_lists()
                self.models_changed.emit()

        self._call_worker = CallableWorker(self._install_converted_files, paths, parent=self)
        self._call_worker.finished_ok.connect(update)
        self._call_worker.failed.connect(lambda msg: self.wc_log.setText(str(msg)))
        self._call_worker.start()

    def _run_export_zip(self) -> None:
        self._export_zip_path = None
        self.ex_save_btn.setEnabled(False)
        self.ex_explorer_btn.setEnabled(False)

        def _upd(item):
            if not isinstance(item, tuple):
                self.ex_log.setText(str(item))
                return
            status, zpath = item
            self.ex_log.setText(str(status))
            if zpath and Path(zpath).is_file():
                self._export_zip_path = str(zpath)
                self.ex_save_btn.setEnabled(True)
                self.ex_explorer_btn.setEnabled(True)

        self._run_gen(
            self.backend.export_voice_model,
            (self.ex_model_combo.currentText(), self.ex_index_combo.currentText() or None),
            _upd,
        )

    def _save_export_zip(self) -> None:
        if not self._export_zip_path or not Path(self._export_zip_path).is_file():
            return
        src = Path(self._export_zip_path)
        dest, _ = QFileDialog.getSaveFileName(
            self, "Save Model ZIP", str(Path.home() / "Downloads" / src.name), "ZIP Archive (*.zip)"
        )
        if dest:
            shutil.copy2(src, dest)
            self.ex_log.setText(f"Saved ZIP to {dest}")

    def _open_export_explorer(self) -> None:
        if self._export_zip_path and Path(self._export_zip_path).is_file() and os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(Path(self._export_zip_path).resolve())])
