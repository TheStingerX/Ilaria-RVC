"""Interactive dark-lavender waveform player backed by FFmpeg peak decoding and Windows MCI."""
from __future__ import annotations

from array import array
import ctypes
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import wave

from PySide6.QtCore import QLineF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from theme import APP_ROOT, VolumeControl, make_button, make_label

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_DIRECT_MCI_EXTS = {".wav", ".mp3"}


def find_ffmpeg() -> str:
    bundled = APP_ROOT / "ffmpeg.exe"
    if bundled.is_file():
        return str(bundled)
    return shutil.which("ffmpeg") or ""


def find_ffprobe() -> str:
    bundled = APP_ROOT / "ffprobe.exe"
    if bundled.is_file():
        return str(bundled)
    return shutil.which("ffprobe") or ""


def _fmt_ms(ms: int) -> str:
    total = max(0, int(ms // 1000))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def decode_waveform_peaks(path: str | Path, num_bars: int = 160) -> tuple[list[float], int]:
    """Decode audio file to downsampled normalized peaks and duration in ms."""
    src = Path(path)
    if not src.is_file() or src.stat().st_size == 0:
        return [], 0

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(src),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "8000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
            timeout=60,
        )
        if proc.returncode == 0 and proc.stdout:
            samples = array("h")
            even_len = len(proc.stdout) - (len(proc.stdout) % 2)
            samples.frombytes(proc.stdout[:even_len])
            total_samples = len(samples)
            if total_samples > 0:
                duration_ms = int(round(total_samples * 1000.0 / 8000.0))
                bars = max(16, min(num_bars, total_samples))
                peaks: list[float] = []
                for i in range(bars):
                    start = (i * total_samples) // bars
                    end = max(start + 1, ((i + 1) * total_samples) // bars)
                    stride = max(1, (end - start) // 128)
                    peak = max(abs(samples[j]) for j in range(start, end, stride))
                    peaks.append(float(peak))
                mx = max(peaks, default=1.0) or 1.0
                return [p / mx for p in peaks], duration_ms

    # Pure-Python WAV fallback if ffmpeg is unavailable
    if src.suffix.lower() == ".wav":
        with wave.open(str(src), "rb") as wf:
            n_frames = wf.getnframes()
            rate = wf.getframerate() or 1
            ch = wf.getnchannels() or 1
            sw = wf.getsampwidth()
            raw = wf.readframes(n_frames)
        duration_ms = int(round(n_frames * 1000.0 / rate))
        if sw == 2 and raw:
            samples = array("h")
            samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
            mono = samples[::ch] if ch > 1 else samples
            total = len(mono)
            if total > 0:
                bars = max(16, min(num_bars, total))
                peaks = []
                for i in range(bars):
                    start = (i * total) // bars
                    end = max(start + 1, ((i + 1) * total) // bars)
                    stride = max(1, (end - start) // 128)
                    peaks.append(float(max(abs(mono[j]) for j in range(start, end, stride))))
                mx = max(peaks, default=1.0) or 1.0
                return [p / mx for p in peaks], duration_ms
    return [0.25] * 48, 0


def _mci_send(command: str) -> tuple[int, str]:
    """Execute a Windows winmm mciSendStringW command; must stay thread-affine per alias."""
    if os.name != "nt":
        return 1, ""
    winmm = ctypes.windll.winmm
    fn = winmm.mciSendStringW
    if not fn.argtypes:
        fn.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
        fn.restype = ctypes.c_uint
    buf = ctypes.create_unicode_buffer(256)
    rc = int(fn(command, buf, len(buf), None))
    return rc, buf.value


class WaveformWidget(QWidget):
    """Clickable and draggable dark-lavender audio waveform display with sub-pixel rendering."""

    seek_requested = Signal(float)
    scrub_started = Signal()
    scrub_moved = Signal(float)
    scrub_finished = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(56)
        self.setMaximumHeight(74)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._peaks: list[float] = []
        self._peaks_version = 0
        self._fraction: float = 0.0
        self._dragging = False
        self._placeholder = "No audio loaded"
        self._cache_unplayed: QPixmap | None = None
        self._cache_played: QPixmap | None = None
        self._cache_key: tuple[int, int, float, int] | None = None

    def _invalidate_cache(self) -> None:
        self._cache_unplayed = None
        self._cache_played = None
        self._cache_key = None

    def _track_bounds(self) -> tuple[float, float]:
        left = 6.5
        track_w = max(1.0, float(self.width()) - 13.0)
        return left, track_w

    def _x_to_fraction(self, x: float) -> float:
        left, track_w = self._track_bounds()
        return max(0.0, min(1.0, (float(x) - left) / track_w))

    def set_peaks(self, peaks: list[float], placeholder: str = "No audio loaded") -> None:
        self._peaks = list(peaks)
        self._peaks_version += 1
        self._placeholder = placeholder
        self._invalidate_cache()
        self.update()

    def set_position(self, fraction: float) -> None:
        clamped = max(0.0, min(1.0, float(fraction)))
        if abs(clamped - self._fraction) > 1e-6:
            self._fraction = clamped
            self.update()

    def clear(self, placeholder: str = "No audio loaded") -> None:
        self._peaks = []
        self._peaks_version += 1
        self._fraction = 0.0
        self._dragging = False
        self._placeholder = placeholder
        self._invalidate_cache()
        self.update()

    def resizeEvent(self, event) -> None:
        self._invalidate_cache()
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        if self._peaks and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            frac = self._x_to_fraction(event.position().x())
            self._fraction = frac
            self.update()
            self.scrub_started.emit()
            self.scrub_moved.emit(frac)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self._peaks and (event.buttons() & Qt.MouseButton.LeftButton):
            frac = self._x_to_fraction(event.position().x())
            self._fraction = frac
            self.update()
            self.scrub_moved.emit(frac)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            if self._peaks:
                frac = self._x_to_fraction(event.position().x())
                self._fraction = frac
                self.update()
                self.scrub_finished.emit(frac)
                self.seek_requested.emit(frac)
            else:
                self.scrub_finished.emit(self._fraction)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _ensure_cache(self) -> None:
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0 or not self._peaks:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (w, h, round(dpr, 3), self._peaks_version)
        if self._cache_key == key and self._cache_played is not None and self._cache_unplayed is not None:
            return

        px_w = max(1, int(round(w * dpr)))
        px_h = max(1, int(round(h * dpr)))
        rect = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))
        left, track_w = self._track_bounds()
        inner_h = max(4.0, rect.height() - 10.0)
        mid_y = rect.center().y()
        count = len(self._peaks)
        step = max(2.5, track_w / max(1, count))
        bar_w = max(1.6, min(3.2, step * 0.58))

        def _render_bars(color_hex: str) -> QPixmap:
            pm = QPixmap(px_w, px_h)
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor(color_hex), bar_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for idx, amp in enumerate(self._peaks):
                cx = left + (idx + 0.5) * (track_w / count)
                half_h = max(2.0, (inner_h * 0.46) * max(0.05, min(1.0, amp)))
                p.drawLine(QLineF(cx, mid_y - half_h, cx, mid_y + half_h))
            p.end()
            return pm

        self._cache_played = _render_bars("#b6a5ff")
        self._cache_unplayed = _render_bars("#4b4870")
        self._cache_key = key

    def paintEvent(self, _event) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        painter.setPen(QPen(QColor("#2a2d40"), 1.0))
        painter.setBrush(QColor("#11131d"))
        painter.drawRoundedRect(rect, 9.0, 9.0)

        if not self._peaks:
            painter.setPen(QColor("#858aa0"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        self._ensure_cache()
        left, track_w = self._track_bounds()
        play_x = left + self._fraction * track_w

        if self._cache_played is not None and play_x > 0.0:
            painter.save()
            painter.setClipRect(QRectF(0.0, 0.0, play_x, float(self.height())))
            painter.drawPixmap(0, 0, self._cache_played)
            painter.restore()

        if self._cache_unplayed is not None and play_x < float(self.width()):
            painter.save()
            painter.setClipRect(QRectF(play_x, 0.0, max(0.0, float(self.width()) - play_x), float(self.height())))
            painter.drawPixmap(0, 0, self._cache_unplayed)
            painter.restore()

        glow_pen = QPen(QColor(182, 165, 255, 80), 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(glow_pen)
        painter.drawLine(QLineF(play_x, rect.top() + 4.0, play_x, rect.bottom() - 4.0))

        head_pen = QPen(QColor("#f4edff"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(head_pen)
        painter.drawLine(QLineF(play_x, rect.top() + 3.5, play_x, rect.bottom() - 3.5))


class AudioPlaybackThread(QThread):
    """Thread-affine Windows MCI playback thread (never locks closed files)."""

    position_changed = Signal(int, int)
    state_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cmd_q: queue.Queue = queue.Queue()
        self._alias_base = f"ilaria_rvc_{id(self)}"
        self._seq = 0
        self._active_alias: str | None = None
        self._temp_wav: Path | None = None
        self._duration_ms = 0
        self._state = "stopped"
        self._volume = 80

    def post(self, action: str, **kwargs) -> None:
        self._cmd_q.put((action, kwargs))

    def shutdown(self) -> None:
        self.post("shutdown")
        self.wait(2500)

    def _cleanup_media(self) -> None:
        if self._active_alias:
            _mci_send(f"stop {self._active_alias}")
            _mci_send(f"close {self._active_alias}")
            self._active_alias = None
        if self._temp_wav is not None:
            try:
                self._temp_wav.unlink(missing_ok=True)
            except OSError:
                pass
            self._temp_wav = None

    def _prepare_playable(self, path: Path) -> tuple[Path, bool]:
        if path.suffix.lower() in _DIRECT_MCI_EXTS:
            return path, False
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required to play compressed formats other than WAV/MP3.")
        fd, tmp = tempfile.mkstemp(prefix="ilaria_play_", suffix=".wav")
        os.close(fd)
        tmp_path = Path(tmp)
        res = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
            timeout=60,
        )
        if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            err = res.stderr.decode("utf-8", errors="replace").strip() if res.stderr else "FFmpeg decode failed."
            raise RuntimeError(err)
        return tmp_path, True

    def _open_media(self, source_path: str, start_ms: int = 0) -> bool:
        self._cleanup_media()
        src = Path(source_path)
        if not src.is_file():
            self.error_occurred.emit("Audio file does not exist.")
            return False

        self.state_changed.emit("loading")
        try:
            playable, is_temp = self._prepare_playable(src)
        except Exception as exc:
            self.state_changed.emit("stopped")
            self.error_occurred.emit(str(exc))
            return False

        if is_temp:
            self._temp_wav = playable

        self._seq += 1
        alias = f"{self._alias_base}_{self._seq}"
        rc, _ = _mci_send(f'open "{playable.resolve()}" type mpegvideo alias {alias}')
        if rc != 0 and not is_temp:
            # Retry via FFmpeg PCM WAV transcode for unusual WAV/MP3 codecs
            try:
                tmp_playable, _ = self._prepare_playable_force_wav(src)
                self._temp_wav = tmp_playable
                self._seq += 1
                alias = f"{self._alias_base}_{self._seq}"
                rc, _ = _mci_send(f'open "{tmp_playable.resolve()}" type mpegvideo alias {alias}')
            except Exception as exc:
                self._cleanup_media()
                self.state_changed.emit("stopped")
                self.error_occurred.emit(str(exc))
                return False

        if rc != 0:
            self._cleanup_media()
            self.state_changed.emit("stopped")
            self.error_occurred.emit(f"Unable to open audio in Windows media player (MCI error {rc}).")
            return False

        self._active_alias = alias
        _mci_send(f"set {alias} time format milliseconds")
        l_rc, l_val = _mci_send(f"status {alias} length")
        self._duration_ms = int(l_val.strip()) if l_rc == 0 and l_val.strip().isdigit() else 0
        _mci_send(f"setaudio {alias} volume to {self._volume * 10}")

        clamped_start = max(0, min(start_ms, self._duration_ms)) if self._duration_ms else max(0, start_ms)
        play_cmd = f"play {alias} from {clamped_start}" if clamped_start > 0 else f"play {alias}"
        p_rc, _ = _mci_send(play_cmd)
        if p_rc != 0:
            self._cleanup_media()
            self.state_changed.emit("stopped")
            self.error_occurred.emit(f"Unable to start playback (MCI error {p_rc}).")
            return False

        _mci_send(f"setaudio {alias} volume to {self._volume * 10}")
        self._state = "playing"
        self.position_changed.emit(clamped_start, self._duration_ms)
        self.state_changed.emit("playing")
        return True

    def _prepare_playable_force_wav(self, path: Path) -> tuple[Path, bool]:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("FFmpeg is unavailable.")
        fd, tmp = tempfile.mkstemp(prefix="ilaria_play_", suffix=".wav")
        os.close(fd)
        tmp_path = Path(tmp)
        res = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
            timeout=60,
        )
        if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError("FFmpeg transcode failed.")
        return tmp_path, True

    def run(self) -> None:
        try:
            while True:
                timeout = 0.04 if self._state == "playing" else 0.5
                try:
                    action, kwargs = self._cmd_q.get(timeout=timeout)
                except queue.Empty:
                    action, kwargs = None, {}

                if action == "shutdown":
                    self._cleanup_media()
                    self._state = "stopped"
                    break

                if action == "set_volume":
                    self._volume = max(0, min(100, int(kwargs.get("volume", 80))))
                    if self._active_alias:
                        _mci_send(f"setaudio {self._active_alias} volume to {self._volume * 10}")

                elif action == "stop":
                    self._cleanup_media()
                    self._state = "stopped"
                    self.state_changed.emit("stopped")
                    self.position_changed.emit(0, self._duration_ms)

                elif action == "play":
                    path = kwargs.get("path", "")
                    start_ms = int(kwargs.get("start_ms", 0))
                    vol = kwargs.get("volume")
                    if vol is not None:
                        self._volume = max(0, min(100, int(vol)))
                    if self._active_alias and self._state == "paused" and not kwargs.get("force_reopen"):
                        _mci_send(f"resume {self._active_alias}")
                        _mci_send(f"setaudio {self._active_alias} volume to {self._volume * 10}")
                        self._state = "playing"
                        p_rc, pos = _mci_send(f"status {self._active_alias} position")
                        if p_rc == 0 and pos.strip().isdigit():
                            self.position_changed.emit(int(pos.strip()), self._duration_ms)
                        self.state_changed.emit("playing")
                    else:
                        self._open_media(path, start_ms=start_ms)

                elif action == "pause":
                    if self._active_alias and self._state == "playing":
                        _mci_send(f"pause {self._active_alias}")
                        self._state = "paused"
                        p_rc, pos = _mci_send(f"status {self._active_alias} position")
                        if p_rc == 0 and pos.strip().isdigit():
                            self.position_changed.emit(int(pos.strip()), self._duration_ms)
                        self.state_changed.emit("paused")

                elif action == "seek":
                    target_ms = max(0, int(kwargs.get("ms", 0)))
                    if self._active_alias:
                        was_playing = self._state == "playing"
                        _mci_send(f"seek {self._active_alias} to {target_ms}")
                        if was_playing:
                            _mci_send(f"play {self._active_alias} from {target_ms}")
                        self.position_changed.emit(target_ms, self._duration_ms)

                # Poll active playback progress
                if self._active_alias and self._state == "playing":
                    m_rc, mode = _mci_send(f"status {self._active_alias} mode")
                    p_rc, pos = _mci_send(f"status {self._active_alias} position")
                    if m_rc == 0 and mode.strip().lower() == "stopped":
                        self._cleanup_media()
                        self._state = "stopped"
                        self.state_changed.emit("stopped")
                        self.position_changed.emit(0, self._duration_ms)
                    elif p_rc == 0 and pos.strip().isdigit():
                        self.position_changed.emit(int(pos.strip()), self._duration_ms)
        finally:
            self._cleanup_media()


class WaveformAudioPlayer(QFrame):
    """Self-contained dark-lavender waveform audio player with Save As and Explorer reveal."""

    _peaks_ready = Signal(int, object, int)

    def __init__(self, title: str = "Output Audio", initial_volume: int = 80, parent=None):
        super().__init__(parent)
        self.setObjectName("waveformCard")
        self._default_title = title
        self._audio_path: Path | None = None
        self._duration_ms = 0
        self._position_ms = 0
        self._display_pos_ms: float = 0.0
        self._target_pos_ms: float = 0.0
        self._target_wall: float = 0.0
        self._last_tick_wall: float = 0.0
        self._seek_suppress_until: float = 0.0
        self._user_scrubbing: bool = False
        self._last_time_text: str = "00:00 / 00:00"
        self._state = "stopped"
        self._load_seq = 0
        self._thread: AudioPlaybackThread | None = None

        self._anim_timer = QTimer(self)
        self._anim_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._anim_timer.setInterval(8)
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self._peaks_ready.connect(self._on_peaks_ready)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # Header row
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title_label = make_label(title, "strong")
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.title_label, 1)

        self.time_label = make_label("00:00 / 00:00", "muted")
        top.addWidget(self.time_label)
        layout.addLayout(top)

        # Waveform
        self.waveform = WaveformWidget()
        self.waveform.scrub_started.connect(self._on_scrub_started)
        self.waveform.scrub_moved.connect(self._on_scrub_moved)
        self.waveform.scrub_finished.connect(self._on_scrub_finished)
        self.waveform.seek_requested.connect(self._on_seek_fraction)
        layout.addWidget(self.waveform)

        # Transport controls
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.play_btn = make_button("Play", self.toggle_play, "primary")
        self.play_btn.setMinimumWidth(78)
        self.stop_btn = make_button("Stop", self.stop)
        self.stop_btn.setMinimumWidth(64)
        controls.addWidget(self.play_btn)
        controls.addWidget(self.stop_btn)

        self.volume_ctrl = VolumeControl(initial=initial_volume, slider_width=88)
        self.volume_ctrl.volume_changed.connect(self._on_volume_changed)
        controls.addWidget(self.volume_ctrl)
        controls.addStretch()

        self.save_btn = make_button("Save As…", self._save_as, tooltip="Save a copy of this audio file")
        self.explorer_btn = make_button("Explorer", self._reveal_in_explorer, tooltip="Show file in Windows Explorer")
        controls.addWidget(self.save_btn)
        controls.addWidget(self.explorer_btn)
        layout.addLayout(controls)

        self._sync_buttons()

    def _set_time_label(self, pos_ms: float) -> None:
        txt = f"{_fmt_ms(int(pos_ms))} / {_fmt_ms(self._duration_ms)}"
        if txt != self._last_time_text:
            self._last_time_text = txt
            self.time_label.setText(txt)

    def _on_anim_tick(self) -> None:
        if self._state != "playing" or self._duration_ms <= 0 or self._user_scrubbing:
            return
        now = time.perf_counter()
        dt_ms = max(0.0, min(50.0, (now - self._last_tick_wall) * 1000.0))
        self._last_tick_wall = now
        expected_ms = self._target_pos_ms + max(0.0, (now - self._target_wall) * 1000.0)
        error_ms = expected_ms - self._display_pos_ms
        if abs(error_ms) > 180.0:
            self._display_pos_ms = max(0.0, min(float(self._duration_ms), expected_ms))
        else:
            speed = max(0.5, min(1.6, 1.0 + error_ms / 180.0))
            self._display_pos_ms = max(0.0, min(float(self._duration_ms), self._display_pos_ms + dt_ms * speed))
        self._position_ms = int(round(self._display_pos_ms))
        self.waveform.set_position(self._display_pos_ms / self._duration_ms)
        self._set_time_label(self._display_pos_ms)

    def _ensure_thread(self) -> AudioPlaybackThread:
        if self._thread is None:
            self._thread = AudioPlaybackThread(self)
            self._thread.position_changed.connect(self._on_position_changed)
            self._thread.state_changed.connect(self._on_state_changed)
            self._thread.error_occurred.connect(self._on_playback_error)
            self._thread.start()
        return self._thread

    def set_volume(self, vol: int) -> None:
        self.volume_ctrl.set_volume(vol, emit=False)
        if self._thread is not None:
            self._thread.post("set_volume", volume=int(vol))

    def set_audio_path(self, path: str | Path | None, title: str = "") -> None:
        self.stop()
        self._load_seq += 1
        seq = self._load_seq
        if not path:
            self._audio_path = None
            self._duration_ms = 0
            self._position_ms = 0
            self._display_pos_ms = 0.0
            self._target_pos_ms = 0.0
            self._seek_suppress_until = 0.0
            self._user_scrubbing = False
            self.title_label.setText(title or self._default_title)
            self._set_time_label(0.0)
            self.waveform.clear("No audio loaded")
            self._sync_buttons()
            return

        src = Path(path)
        if not src.is_file():
            self._audio_path = None
            self._duration_ms = 0
            self._position_ms = 0
            self._display_pos_ms = 0.0
            self._target_pos_ms = 0.0
            self._seek_suppress_until = 0.0
            self._user_scrubbing = False
            self.title_label.setText(title or self._default_title)
            self._set_time_label(0.0)
            self.waveform.clear("Audio file unavailable")
            self._sync_buttons()
            return

        self._audio_path = src
        self._duration_ms = 0
        self._position_ms = 0
        self._display_pos_ms = 0.0
        self._target_pos_ms = 0.0
        self._seek_suppress_until = 0.0
        self._user_scrubbing = False
        self.title_label.setText(title or src.name)
        self._set_time_label(0.0)
        self.waveform.clear("Loading waveform…")
        self._sync_buttons()

        def _scan():
            try:
                peaks, dur_ms = decode_waveform_peaks(src)
            except Exception:
                peaks, dur_ms = [0.2] * 48, 0
            self._peaks_ready.emit(seq, peaks, dur_ms)

        threading.Thread(target=_scan, name="WaveformScan", daemon=True).start()

    def _on_peaks_ready(self, seq: int, peaks: list[float], dur_ms: int) -> None:
        if seq != self._load_seq:
            return
        self._duration_ms = max(self._duration_ms, dur_ms)
        self.waveform.set_peaks(peaks)
        self._set_time_label(self._display_pos_ms)

    def clear(self) -> None:
        self.set_audio_path(None)

    def toggle_play(self) -> None:
        if not self._audio_path or not self._audio_path.is_file():
            return
        thread = self._ensure_thread()
        if self._state == "playing":
            thread.post("pause")
        elif self._state == "paused":
            thread.post("play", path=str(self._audio_path), volume=self.volume_ctrl.volume())
        else:
            thread.post(
                "play",
                path=str(self._audio_path),
                start_ms=self._position_ms,
                volume=self.volume_ctrl.volume(),
                force_reopen=True,
            )

    def stop(self) -> None:
        self._anim_timer.stop()
        self._user_scrubbing = False
        self._position_ms = 0
        self._display_pos_ms = 0.0
        self._target_pos_ms = 0.0
        self._seek_suppress_until = 0.0
        self.waveform.set_position(0.0)
        if self._thread is not None:
            self._thread.post("stop")
        self._state = "stopped"
        self._set_time_label(0.0)
        self._sync_buttons()

    def _on_scrub_started(self) -> None:
        self._user_scrubbing = True

    def _on_scrub_moved(self, fraction: float) -> None:
        if self._duration_ms <= 0:
            return
        clamped = max(0.0, min(1.0, float(fraction)))
        target_ms = clamped * self._duration_ms
        self._display_pos_ms = target_ms
        self._position_ms = int(round(target_ms))
        self._set_time_label(target_ms)

    def _on_scrub_finished(self, _fraction: float) -> None:
        self._user_scrubbing = False

    def _on_seek_fraction(self, fraction: float) -> None:
        if self._duration_ms <= 0:
            return
        self._user_scrubbing = False
        clamped = max(0.0, min(1.0, float(fraction)))
        target_ms = clamped * self._duration_ms
        now = time.perf_counter()
        self._display_pos_ms = target_ms
        self._target_pos_ms = target_ms
        self._target_wall = now
        self._last_tick_wall = now
        self._seek_suppress_until = now + 0.18
        self._position_ms = int(round(target_ms))
        self.waveform.set_position(clamped)
        self._set_time_label(target_ms)
        if self._thread is not None and self._state in ("playing", "paused"):
            self._thread.post("seek", ms=self._position_ms)

    def _on_volume_changed(self, vol: int) -> None:
        if self._thread is not None:
            self._thread.post("set_volume", volume=vol)

    def _on_position_changed(self, pos_ms: int, dur_ms: int) -> None:
        if dur_ms > 0:
            self._duration_ms = dur_ms
        now = time.perf_counter()
        if self._user_scrubbing or now < self._seek_suppress_until:
            return
        pos_f = float(max(0, pos_ms))
        self._target_pos_ms = pos_f
        self._target_wall = now
        if self._state == "playing":
            if abs(pos_f - self._display_pos_ms) > 180.0:
                self._display_pos_ms = pos_f
                self._position_ms = int(round(pos_f))
                if self._duration_ms > 0:
                    self.waveform.set_position(pos_f / self._duration_ms)
                self._set_time_label(pos_f)
        elif self._state == "paused":
            if abs(pos_f - self._display_pos_ms) > 80.0:
                self._display_pos_ms = pos_f
                self._position_ms = int(round(pos_f))
                if self._duration_ms > 0:
                    self.waveform.set_position(pos_f / self._duration_ms)
                self._set_time_label(pos_f)
        else:
            self._display_pos_ms = pos_f
            self._position_ms = int(round(pos_f))
            frac = (pos_f / self._duration_ms) if self._duration_ms > 0 else 0.0
            self.waveform.set_position(frac)
            self._set_time_label(pos_f)

    def _on_state_changed(self, state: str) -> None:
        self._state = state
        now = time.perf_counter()
        if state == "playing":
            self._target_pos_ms = float(self._position_ms)
            self._display_pos_ms = float(self._position_ms)
            self._target_wall = now
            self._last_tick_wall = now
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            self._anim_timer.stop()
            if state == "stopped":
                self._position_ms = 0
                self._display_pos_ms = 0.0
                self._target_pos_ms = 0.0
                self._user_scrubbing = False
                self.waveform.set_position(0.0)
                self._set_time_label(0.0)
        self._sync_buttons()

    def _on_playback_error(self, message: str) -> None:
        self._anim_timer.stop()
        self._state = "stopped"
        self._sync_buttons()
        QMessageBox.warning(self, "Audio Playback", message)

    def _sync_buttons(self) -> None:
        has_file = self._audio_path is not None and self._audio_path.is_file()
        self.play_btn.setEnabled(has_file and self._state != "loading")
        self.stop_btn.setEnabled(has_file and self._state in ("playing", "paused"))
        self.save_btn.setEnabled(has_file)
        self.explorer_btn.setEnabled(has_file)
        if self._state == "playing":
            self.play_btn.setText("Pause")
        elif self._state == "paused":
            self.play_btn.setText("Resume")
        elif self._state == "loading":
            self.play_btn.setText("Loading…")
        else:
            self.play_btn.setText("Play")

    def _save_as(self) -> None:
        if not self._audio_path or not self._audio_path.is_file():
            return
        ext = self._audio_path.suffix.lower().lstrip(".") or "wav"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Save Audio Output",
            str(Path.home() / "Downloads" / self._audio_path.name),
            f"Audio (*.{ext});;All Files (*.*)",
        )
        if not dest:
            return
        try:
            shutil.copy2(self._audio_path, dest)
        except OSError as exc:
            QMessageBox.warning(self, "Save Audio", f"Could not save audio:\n{exc}")

    def _reveal_in_explorer(self) -> None:
        if not self._audio_path or not self._audio_path.is_file():
            return
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(self._audio_path.resolve())])

    def cleanup(self) -> None:
        self._anim_timer.stop()
        if self._thread is not None:
            self._thread.shutdown()
            self._thread = None
