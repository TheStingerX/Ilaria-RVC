"""Automated offscreen unit & integration tests for Ilaria RVC Desktop."""
from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
import wave

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

DESKTOP_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = DESKTOP_ROOT.parent
PROJECT_ROOT = APP_ROOT.parent
QT_DEPS = DESKTOP_ROOT / "dependencies" / "qt"
if QT_DEPS.is_dir() and str(QT_DEPS) not in sys.path:
    sys.path.insert(0, str(QT_DEPS))
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget, QTextBrowser

from audio_player import WaveformAudioPlayer, decode_waveform_peaks
from rvc_backend import RVCBackend, _build_resilient_edge_caller
from studio import Studio
from theme import ASSETS_DIR, FluidMarkdownPanel, load_stylesheet


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(load_stylesheet())

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.app.processEvents()
        cls.app = None
        gc.collect()

    def test_01_pyside6_and_torch_coexist(self):
        import PySide6
        import torch

        self.assertTrue(bool(PySide6.__version__))
        self.assertTrue(bool(torch.__version__))
        self.assertIsInstance(torch.cuda.is_available(), bool)

    def test_02_assets_and_launcher_executable(self):
        for rel in ("style.qss", "icon.png", "icon.ico", "chevron.png"):
            p = ASSETS_DIR / rel
            self.assertTrue(p.is_file(), f"Missing asset: {p}")
            self.assertGreater(p.stat().st_size, 0)

        qss = load_stylesheet()
        self.assertNotIn("__CHEVRON__", qss)
        self.assertIn("#b6a5ff", qss)
        self.assertIn("QListWidget#sideNav", qss)

        exe = PROJECT_ROOT / "Ilaria RVC.exe"
        self.assertTrue(exe.is_file(), f"Missing launcher exe: {exe}")
        self.assertEqual(exe.read_bytes()[:2], b"MZ")

    def test_03_fluid_markdown_panel_native_widgets(self):
        if str(APP_ROOT / "ilaria") not in sys.path:
            sys.path.insert(0, str(APP_ROOT / "ilaria"))
        from ilaria_pretrain_catalog import choices, describe

        panel = FluidMarkdownPanel("Empty")
        catalog_choices = choices()
        self.assertGreater(len(catalog_choices), 0)
        panel.set_markdown(describe(catalog_choices[0]))
        self.assertEqual(len(panel.findChildren(QTextBrowser)), 0)
        chips = panel.findChildren(QPushButton)
        self.assertGreaterEqual(len(chips), 2)

        escaped_md = (
            "### Aerylla\\_v2.pth\n"
            "| Property | Information |\n"
            "| --- | --- |\n"
            "| Shape | \\[1, 192\\] |\n\n"
            "**SHA-256:** `deadbeef`\n"
        )
        panel.set_markdown(escaped_md)
        plain_texts = [lbl.text() for lbl in panel.findChildren(QLabel)]
        joined = "\n".join(plain_texts)
        self.assertIn("Aerylla_v2.pth", joined)
        self.assertIn("[1, 192]", joined)
        self.assertNotIn(r"\_", joined)
        self.assertNotIn(r"\[", joined)
        self.assertIn("deadbeef", joined)
        self.assertEqual(len(panel.findChildren(QTextBrowser)), 0)

        big_rows = ["| Tensor | Shape | Elements |", "| --- | --- | ---: |"]
        for idx in range(35):
            big_rows.append(f"| layer\\_{idx}.weight | \\[16, 16\\] | 256 |")
        panel.set_markdown("\n".join(big_rows))
        tables = panel.findChildren(QTableWidget)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].rowCount(), 35)
        self.assertEqual(tables[0].item(0, 0).text(), "layer_0.weight")
        self.assertEqual(tables[0].item(0, 1).text(), "[16, 16]")
        panel.deleteLater()
        self.app.processEvents()

    def test_04_waveform_player_loads_wav(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone.wav"
            sr = 16000
            frames = bytearray()
            for i in range(int(sr * 0.25)):
                sample = int(12000 * math.sin(2 * math.pi * 440 * i / sr))
                frames.extend(struct.pack("<h", sample))
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(bytes(frames))

            peaks, dur_ms = decode_waveform_peaks(wav_path, num_bars=64)
            self.assertGreaterEqual(len(peaks), 16)
            self.assertGreater(dur_ms, 150)

            player = WaveformAudioPlayer("Test Tone")
            player.resize(480, 120)
            player.set_audio_path(wav_path, "tone.wav")
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not player.waveform._peaks:
                self.app.processEvents()
                time.sleep(0.02)
            self.assertGreater(len(player.waveform._peaks), 0)

            grabbed = player.waveform.grab()
            self.assertFalse(grabbed.isNull())
            self.assertIsNotNone(player.waveform._cache_played)
            self.assertIsNotNone(player.waveform._cache_unplayed)
            self.assertFalse(player.waveform._cache_played.isNull())
            self.assertFalse(player.waveform._cache_unplayed.isNull())

            player._duration_ms = 4000
            player._on_state_changed("playing")
            self.assertTrue(player._anim_timer.isActive())

            fractions = [player.waveform._fraction]
            for _ in range(5):
                player._last_tick_wall -= 0.020
                player._target_wall -= 0.020
                player._on_anim_tick()
                fractions.append(player.waveform._fraction)
                self.assertGreater(fractions[-1], fractions[-2])

            # Inject slightly lagging MCI position tick; PLL must keep gliding forward without backward jump
            player._on_position_changed(int(player._display_pos_ms - 25), 4000)
            player._last_tick_wall -= 0.020
            player._target_wall -= 0.020
            player._on_anim_tick()
            fractions.append(player.waveform._fraction)
            self.assertGreater(fractions[-1], fractions[-2])

            player.stop()
            self.assertFalse(player._anim_timer.isActive())
            self.assertEqual(player.waveform._fraction, 0.0)
            player.cleanup()
            self.assertFalse(player._anim_timer.isActive())
            player.deleteLater()
            self.app.processEvents()

    def test_05_studio_sidebar_and_backend_integration(self):
        win = Studio(smoke_test=True, init_backend=False)
        try:
            self.assertEqual(win.side_nav.count(), 6)
            self.assertEqual(win.stack.count(), 6)

            expected_order = [
                "Training",
                "Inference",
                "Text-to-Speech",
                "Models",
                "Advanced Stuff",
                "System & Updates",
            ]
            nav_texts = [win.side_nav.item(i).text() for i in range(win.side_nav.count())]
            for idx, title in enumerate(expected_order):
                self.assertIn(title, nav_texts[idx])
            self.assertFalse(any("Glossary" in txt for txt in nav_texts))

            self.assertEqual(len(win.header_link_buttons), 3)
            self.assertFalse(hasattr(win, "badge_device"))
            self.assertFalse(hasattr(win, "badge_torch"))
            self.assertFalse(hasattr(win, "badge_voice"))

            self.assertEqual(win.page_advanced.tabs.count(), 3)
            self.assertEqual(win.page_advanced.tabs.tabText(0), "Dashboard")
            self.assertEqual(win.page_advanced.tabs.tabText(1), "Audio Analyzer")
            self.assertEqual(win.page_advanced.tabs.tabText(2), "Training Downloads")
            downloads = win.page_advanced.downloads
            self.assertIs(win.page_advanced.tabs.widget(2), downloads)
            self.assertFalse(hasattr(win.page_models, "rec_combo"))
            self.assertFalse(downloads.em_btn.isEnabled())
            self.assertFalse(downloads.rec_btn.isEnabled())
            self.assertEqual(len(win.findChildren(QTextBrowser)), 0)

            summary = win.backend.initialize(preload_rmvpe_model=False)
            self.assertTrue(win.backend.initialized)
            win._on_backend_ready(summary)
            self.assertNotIn("gradio", sys.modules)
            self.assertEqual(downloads.em_choice_combo.count(), len(win.backend.embedder_download_choices()))
            self.assertEqual(downloads.rec_combo.count(), len(win.backend.recommended_pretrained_choices()))
            win.page_training.get_pair_btn.click()
            self.assertIs(win.stack.currentWidget(), win.page_advanced)
            self.assertIs(win.page_advanced.tabs.currentWidget(), downloads)
            downloads.rec_combo.setCurrentIndex(0)
            self.assertTrue(downloads.rec_btn.isEnabled())
            downloads.rec_combo.setEditText("no such pair")
            self.assertFalse(downloads.rec_btn.isEnabled())
            downloads.rate_group.button(32000).click()
            self.assertGreater(downloads.rec_combo.count(), 0)
            self.assertTrue(all("32 kHz" in downloads.rec_combo.itemText(i)
                                for i in range(downloads.rec_combo.count())))
            downloads.rate_group.button(0).click()
            self.assertEqual(downloads.rec_combo.count(), len(win.backend.recommended_pretrained_choices()))
            downloads.link_btn.click()
            self.assertFalse(downloads.links.isHidden())
            self.assertTrue(downloads.catalog.isHidden())
            downloads.pt_url_edit.setText("https://huggingface.co/example/pair")
            self.assertTrue(downloads.pt_btn.isEnabled())
            downloads.catalog_btn.click()
            self.assertFalse(downloads.catalog.isHidden())
            self.assertTrue(downloads.links.isHidden())
            win.page_training.embedder_combo.setCurrentText("spin-v2")
            win.page_training.get_embedder_btn.click()
            self.assertEqual(downloads.em_choice_combo.currentText(), "spin-v2")
            self.assertFalse(win.page_dashboard.live_timer.isActive())

            for row in range(6):
                win.side_nav.setCurrentRow(row)
                self.app.processEvents()
                self.assertEqual(win.stack.currentIndex(), row)
                if win.stack.widget(row) is win.page_advanced:
                    for tab_idx in range(win.page_advanced.tabs.count()):
                        win.page_advanced.tabs.setCurrentIndex(tab_idx)
                        self.app.processEvents()

            # Verify training controls react to RefineGAN constraints cleanly
            res = win.backend.update_training_controls(
                vocoder="RefineGAN",
                rate="48k",
                pitch=False,
                embedder="contentvec",
                target="Epochs",
                cache=False,
                precision="FP32",
                pretrain="Auto (official pretrained for current settings)",
                generator="",
                discriminator="",
                method="rmvpe",
                preview=False,
            )
            self.assertEqual(res["pitch"].get("value"), True)
            self.assertEqual(res["rate"].get("value"), "32k")

            models, indexes = win.backend.list_models_and_indexes()
            self.assertIsInstance(models, list)
            self.assertIsInstance(indexes, list)
            self.assertEqual(win.page_tts.rvc_model_combo.count(), len(models))

            demo_sid = models[0] if models else "demo.pth"
            win.page_tts.sync_voice_info(
                {
                    "loaded": True,
                    "sid": demo_sid,
                    "tgt_sr": 32000,
                    "version": "v2",
                    "if_f0": 1,
                    "vocoder": "HiFi-GAN",
                    "max_spk": 1,
                    "matched_index": "",
                }
            )
            self.assertEqual(win.page_tts.rvc_model_combo.currentText(), demo_sid)
            self.assertIn("32k · v2", win.page_tts.active_voice_badge.text())
            win.page_tts.rvc_refresh_btn.click()
            self.app.processEvents()

            # Clicking Refresh buttons must not leak QPushButton.clicked(bool) into addItems
            refresh_btns = [
                b for b in win.page_dashboard.findChildren(QPushButton)
                if b.text() == "Refresh List"
            ] + [
                b for b in win.page_models.findChildren(QPushButton)
                if b.text() in ("Refresh", "Refresh Model List")
            ] + [
                b for b in win.page_training.findChildren(QPushButton)
                if b.text() == "Refresh"
            ]
            self.assertGreaterEqual(len(refresh_btns), 5)
            for b in refresh_btns:
                b.click()
            self.app.processEvents()
        finally:
            win._force_closing = True
            win.close()
            win.deleteLater()
            self.app.processEvents()

    def test_step_status_and_log_selection(self):
        win = Studio(smoke_test=True, init_backend=False)
        try:
            page = win.page_training
            page._active_step = 1
            page._set_workflow_busy(1)
            page._finish_step("Error: No dataset found. Upload audio first.")
            self.assertEqual(win.metrics_badge.text(), "Error")
            self.assertIn("No dataset", page.step_logs.currentWidget().toPlainText())
            page._active_step = 4
            page._set_workflow_busy(4)
            status = ("STOPPED! Training saved | Epoch: 5", "", None, [])
            page._update_step(status)
            page._finish_step(status)
            self.assertEqual(win.metrics_badge.text(), "Saved")
            self.assertIn("Epoch: 5", page.step_logs.currentWidget().toPlainText())
            page.log_choice.setCurrentIndex(0)
            self.assertIn("No dataset", page.step_logs.currentWidget().toPlainText())
            page._release_step()
            self.assertTrue(all(button.isEnabled() for button in page._steps))
        finally:
            win.close()
            win.deleteLater()
            self.app.processEvents()

    def test_06_edge_tts_resilient_retry_and_fallback(self):
        import json
        from types import SimpleNamespace

        # 1. Pure punctuation is rejected immediately without invoking worker subprocess
        called = []
        fake_mod = SimpleNamespace(
            __file__=str(APP_ROOT / "ilaria" / "ilaria_tts.py"),
            _run=lambda cmd, timeout, payload: called.append(payload),
        )
        caller = _build_resilient_edge_caller("python.exe", fake_mod, sleep_fn=lambda _s: None)
        with self.assertRaises(ValueError):
            caller(
                {"operation": "synthesize", "text": "...", "voice": "it-IT-ElsaNeural", "pitch": "+0Hz"},
                30,
            )
        self.assertEqual(len(called), 0)

        # 2. Transient NoAudioReceived on first attempt recovers on immediate retry
        attempts_1 = []

        def _transient_then_ok(_cmd, _timeout, payload):
            attempts_1.append(json.loads(payload))
            if len(attempts_1) == 1:
                return SimpleNamespace(returncode=1, stdout="NoAudioReceived: transient", stderr="")
            return SimpleNamespace(returncode=0, stdout="true", stderr="")

        caller_1 = _build_resilient_edge_caller(
            "python.exe",
            SimpleNamespace(__file__=fake_mod.__file__, _run=_transient_then_ok),
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(
            caller_1(
                {"operation": "synthesize", "text": "Ciao mondo", "voice": "en-US-AndrewMultilingualNeural", "rate": "+0%", "volume": "+0%", "pitch": "+0Hz"},
                30,
            )
        )
        self.assertEqual(len(attempts_1), 2)

        # 3. Persistent NoAudioReceived with source_pitch=+50Hz falls back to +0Hz and succeeds
        attempts_2 = []

        def _reject_pitch_then_ok(_cmd, _timeout, payload):
            req = json.loads(payload)
            attempts_2.append(req)
            if req.get("pitch") != "+0Hz":
                return SimpleNamespace(returncode=1, stdout="NoAudioReceived: No audio was received.", stderr="")
            return SimpleNamespace(returncode=0, stdout="true", stderr="")

        caller_2 = _build_resilient_edge_caller(
            "python.exe",
            SimpleNamespace(__file__=fake_mod.__file__, _run=_reject_pitch_then_ok),
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(
            caller_2(
                {"operation": "synthesize", "text": "Ciao mondo", "voice": "it-IT-GiuseppeMultilingualNeural", "rate": "+0%", "volume": "+0%", "pitch": "+50Hz"},
                30,
            )
        )
        self.assertEqual([a["pitch"] for a in attempts_2], ["+50Hz", "+50Hz", "+0Hz"])


if __name__ == "__main__":
    unittest.main()
