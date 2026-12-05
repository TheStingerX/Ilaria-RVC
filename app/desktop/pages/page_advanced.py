"""Sidebar Page 5: Advanced Stuff Hub (Dashboard & Audio Analyzer)."""
from __future__ import annotations

from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget


class AdvancedStuffPage(QWidget):
    """Combines Training Dashboard and Audio Analyzer under one sidebar workspace."""

    def __init__(self, dashboard_page: QWidget, analyzer_page: QWidget, compact: bool = False, parent=None):
        super().__init__(parent)
        self.dashboard_page = dashboard_page
        self.analyzer_page = analyzer_page
        self._page_active = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.dashboard_page, "Dashboard")
        self.tabs.addTab(self.analyzer_page, "Audio Analyzer")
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
