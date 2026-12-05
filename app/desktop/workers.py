"""Background QThread workers for non-blocking backend initialization, generators, and tasks."""
from __future__ import annotations

import re

from PySide6.QtCore import QThread, Signal

_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%")


def extract_percentage(text: str) -> float | None:
    if not text:
        return None
    matches = _PCT_RE.findall(str(text))
    if not matches:
        return None
    try:
        val = float(matches[-1])
        return max(0.0, min(100.0, val))
    except ValueError:
        return None


class BackendInitWorker(QThread):
    ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, backend, *, preload_rmvpe_model: bool = True, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.preload_rmvpe_model = preload_rmvpe_model

    def run(self) -> None:
        try:
            summary = self.backend.initialize(preload_rmvpe_model=self.preload_rmvpe_model)
            self.ready.emit(summary)
        except Exception as exc:
            import traceback
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class GeneratorWorker(QThread):
    """Consumes a backend generator callable in a background thread."""

    update = Signal(object)
    progress = Signal(float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, parent=None, **kwargs):
        super().__init__(parent)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self) -> None:
        last_item = None
        iterator = None
        try:
            iterator = iter(self.fn(*self.args, **self.kwargs))
            for item in iterator:
                if self.isInterruptionRequested():
                    break
                last_item = item
                self.update.emit(item)
                text_probe = item[0] if isinstance(item, tuple) and item else item
                if isinstance(text_probe, str):
                    pct = extract_percentage(text_probe)
                    if pct is not None:
                        self.progress.emit(pct)
            self.finished_ok.emit(last_item)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if iterator is not None and hasattr(iterator, "close"):
                try:
                    iterator.close()
                except Exception:
                    pass


class CallableWorker(QThread):
    """Runs any synchronous backend callable off the GUI thread."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, parent=None, **kwargs):
        super().__init__(parent)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
            if not self.isInterruptionRequested():
                self.finished_ok.emit(result)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
