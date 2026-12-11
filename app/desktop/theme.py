"""Shared Ilaria dark-lavender theme helpers, custom widgets, and Markdown HTML formatter."""
from __future__ import annotations

import html
from pathlib import Path
import re
import sys
import webbrowser

DESKTOP_ROOT = Path(__file__).resolve().parent
APP_ROOT = DESKTOP_ROOT.parent
PROJECT_ROOT = APP_ROOT.parent
ASSETS_DIR = DESKTOP_ROOT / "assets"
LOGS_DIR = DESKTOP_ROOT / "logs"

_QT_DEPS = DESKTOP_ROOT / "dependencies" / "qt"
if _QT_DEPS.is_dir() and str(_QT_DEPS) not in sys.path:
    sys.path.insert(0, str(_QT_DEPS))

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPropertyAnimation, QRect, QRectF, Qt, Signal, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


# A single 24-unit stroke grid keeps the icons consistent on Windows and Linux.
_ICONS = {
    "training": "M3 10v4 M7.5 6v12 M12 2.5v19 M16.5 8v8 M21 5v14",
    "mic": "M8 6a4 4 0 0 1 8 0v5a4 4 0 0 1-8 0z M4.5 10v1a7.5 7.5 0 0 0 15 0v-1 M12 19v3 M9 22h6",
    "speech": "M6 3.5h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3h-8l-5 3v-3.2a3 3 0 0 1-2-2.8v-9a3 3 0 0 1 3-3z M7 9h10 M7 13h6",
    "models": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "advanced": "M5 3v9m0 5v4 M12 3v4m0 5v9 M19 3v11m0 5v2 M2.5 14.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0 M9.5 9.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0 M16.5 16.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0",
    "system": "M3 4h18v13H3z M12 17v4 M8 21h8 M8 10.5l2.5 2.5L16 8",
    "console": "M3 5l7 7-7 7 M12 19h9",
    "folder": "M2 5h7l3 3h10v12H2z M2 11h20",
    "upload": "M12 16V3 M6 9l6-6 6 6 M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4",
    "download": "M12 3v13 M6 10l6 6 6-6 M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4",
    "heart": "M12 21 3.8 12.5C-2 6 6.7-1 12 6.4 17.3-1 26 6 20.2 12.5Z",
}


def studio_icon(name: str, size: int = 18, color: str = "#c2b5ff") -> QIcon:
    fill = color if name == "heart" else "none"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size * 2}" height="{size * 2}" '
           f'viewBox="0 0 24 24"><path d="{_ICONS[name]}" stroke="{color}" fill="{fill}" '
           'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pix = QPixmap()
    pix.loadFromData(svg.encode(), "SVG")
    pix.setDevicePixelRatio(2)
    icon = QIcon(pix)
    icon.addPixmap(pix, QIcon.Mode.Selected)
    return icon


def motion_enabled(widget: QWidget) -> bool:
    return widget.isVisible() and bool(widget.style().styleHint(QStyle.StyleHint.SH_Widget_Animate))


def load_stylesheet() -> str:
    qss_path = ASSETS_DIR / "style.qss"
    text = qss_path.read_text(encoding="utf-8")
    chevron = (ASSETS_DIR / "chevron.png").as_posix()
    chevron_up = (ASSETS_DIR / "chevron-up.svg").as_posix()
    tick = (ASSETS_DIR / "checkbox-tick.svg").as_posix()
    return (text.replace("__CHEVRON__", chevron)
            .replace("__CHEVRON_UP__", chevron_up)
            .replace("__CHECKBOX_TICK__", tick))


def make_label(text: str, object_name: str = "", word_wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    if object_name:
        lbl.setObjectName(object_name)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setWordWrap(word_wrap)
    return lbl


def make_badge(text: str, tone: str = "badge") -> QLabel:
    """tone: 'badge' | 'badgeOk' | 'badgeWarn' | 'badgeErr'"""
    lbl = make_label(text, tone)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return lbl


def set_badge(lbl: QLabel, text: str, tone: str = "badge") -> None:
    lbl.setText(text)
    if lbl.objectName() == tone:
        return
    lbl.setObjectName(tone)
    lbl.style().unpolish(lbl)
    lbl.style().polish(lbl)
    lbl.update()


class SelectionAccent(QFrame):
    """Keep the live page interactive while its navigation marker glides into place."""

    def __init__(self, view: QTabBar | QListWidget):
        self._tabs = isinstance(view, QTabBar)
        super().__init__(view if self._tabs else view.viewport())
        self._view = view
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setObjectName("tabAccent" if self._tabs else "navAccent")
        self._animation = QPropertyAnimation(self, b"geometry", self)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.setDuration(175)
        self.hide()
        if self._tabs:
            view.setCursor(Qt.CursorShape.PointingHandCursor)
            view.currentChanged.connect(self._select)
        else:
            view.currentRowChanged.connect(self._select)
            view.verticalScrollBar().valueChanged.connect(self._sync)
        view.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Show, QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self._sync()
        return False

    def _sync(self, *_):
        self._select(self._view.currentIndex() if self._tabs else self._view.currentRow(), False)

    def _select(self, row, animate=True):
        view = self._view
        if row < 0:
            self.hide()
            return
        if self._tabs:
            r = view.tabRect(row)
            target = QRect(r.x() + 8, r.bottom() - 3, max(0, r.width() - 16), 3)
        else:
            r = view.visualItemRect(view.item(row))
            target = QRect(r.x() + 1, r.y() + 9, 3, max(0, r.height() - 22))
        if not target.isValid() or (self._animation.state() == QPropertyAnimation.State.Running
                                   and self._animation.endValue() == target):
            return
        self._animation.stop()
        if animate and motion_enabled(self):
            self._animation.setStartValue(self.geometry())
            self._animation.setEndValue(target)
            self._animation.start()
        else:
            self.setGeometry(target)
        self.show()


def make_card(heading: str = "", compact: bool = False, object_name: str = "card") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName(object_name)
    layout = QVBoxLayout(frame)
    v_margin = 10 if compact else 15
    layout.setContentsMargins(16, v_margin, 16, v_margin)
    layout.setSpacing(6 if compact else 10)
    if heading:
        layout.addWidget(make_label(heading, "section" if object_name == "card" else "subsection"))
    return frame, layout


def make_subcard(heading: str = "") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("subcard")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 13, 16, 13)
    layout.setSpacing(10)
    if heading:
        layout.addWidget(make_label(heading, "subsection"))
    return frame, layout


def make_divider() -> QFrame:
    line = QFrame()
    line.setObjectName("divider")
    line.setFrameShape(QFrame.Shape.HLine)
    return line


def make_button(text: str, callback=None, object_name: str = "", tooltip: str = "") -> QPushButton:
    btn = QPushButton(text)
    if object_name:
        btn.setObjectName(object_name)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    if callback is not None:
        btn.clicked.connect(lambda _checked=False, cb=callback: cb())
    return btn


def configure_combo(combo: QComboBox) -> QComboBox:
    combo.setCursor(Qt.CursorShape.PointingHandCursor)
    combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    view = combo.view()
    if view is not None:
        view.setObjectName("outputFormats")
    return combo


class NoWheelFilter(QObject):
    """Prevent mouse-wheel events on settings boxes from altering values; scroll enclosing area instead."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._forwarding = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.Wheel
            and isinstance(watched, (QComboBox, QAbstractSpinBox, QAbstractSlider))
            and not isinstance(watched, QScrollBar)
        ):
            event.ignore()
            if not self._forwarding and isinstance(watched, QWidget):
                anc = watched.parentWidget()
                while anc is not None:
                    if isinstance(anc, QAbstractScrollArea):
                        sb = anc.verticalScrollBar()
                        if sb is not None and sb.maximum() > 0:
                            self._forwarding = True
                            try:
                                if isinstance(anc, SmoothScrollArea):
                                    anc.wheelEvent(event)
                                else:
                                    QApplication.sendEvent(sb, event)
                            finally:
                                self._forwarding = False
                            break
                    anc = anc.parentWidget()
            return True
        return False


def install_no_wheel_guard(app: QApplication | None = None) -> None:
    """Install the application-wide settings scroll-wheel guard once."""
    target = app or QApplication.instance()
    if target is None or getattr(target, "_ilaria_no_wheel_filter", None) is not None:
        return
    flt = NoWheelFilter(target)
    target._ilaria_no_wheel_filter = flt
    target.installEventFilter(flt)


def set_combo_data_or_append(combo: QComboBox, value: str, fallback: str = "0") -> None:
    target = (value or fallback).strip()
    idx = combo.findData(target)
    if idx < 0:
        idx = combo.findData(target.upper())
    if idx < 0 and target:
        combo.addItem(target, target)
        idx = combo.findData(target)
    combo.setCurrentIndex(max(0, idx))


class SmoothScrollArea(QScrollArea):
    """Ease mouse-wheel notches. Keep trackpad, scrollbar and keyboard input direct."""

    def __init__(self):
        super().__init__()
        bar = self.verticalScrollBar()
        self._scroll = QPropertyAnimation(bar, b"value", self)
        self._scroll.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll.setDuration(135)
        bar.sliderPressed.connect(self._scroll.stop)
        bar.actionTriggered.connect(self._scroll.stop)

    def hideEvent(self, event):
        self._scroll.stop()
        super().hideEvent(event)

    def wheelEvent(self, event):
        bar = self.verticalScrollBar()
        dy = event.angleDelta().y()
        if (not dy or dy % 120 or not event.pixelDelta().isNull() or event.modifiers()
                or not bar.maximum() or not motion_enabled(self)):
            self._scroll.stop()
            super().wheelEvent(event)
            return
        start = bar.value()
        base = start
        if self._scroll.state() == QPropertyAnimation.State.Running:
            pending = self._scroll.endValue()
            if (pending - start) * dy < 0:
                base = pending
            self._scroll.stop()
        step = min(bar.pageStep(), QApplication.wheelScrollLines() * self.fontMetrics().height())
        target = max(0, min(bar.maximum(), base - (dy // 120) * step))
        if target == start:
            event.ignore()
            return
        self._scroll.setStartValue(start)
        self._scroll.setEndValue(target)
        self._scroll.start()
        event.accept()


def make_scroll_tab(compact: bool = False) -> tuple[QScrollArea, QWidget, QVBoxLayout]:
    scroll = SmoothScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    content = QWidget()
    content.setObjectName("scrollContent")
    layout = QVBoxLayout(content)
    margin = 10 if compact else 14
    layout.setContentsMargins(0, margin, 5, margin)
    layout.setSpacing(margin)
    scroll.setWidget(content)
    return scroll, content, layout


class Switch(QCheckBox):
    """Lavender pill toggle switch matching Ilaria Dataset Studio & Ilaria Music."""

    def __init__(self, checked: bool = False, tooltip: str = "", parent=None):
        super().__init__(parent)
        self.setFixedSize(38, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setChecked(checked)
        self._position = float(checked)
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(150)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._set_position)
        self.toggled.connect(self._animate_toggle)
        if tooltip:
            self.setToolTip(tooltip)

    def hitButton(self, position):
        # The painted switch fills the widget, beyond QCheckBox's native indicator.
        return self.rect().contains(position)

    def _set_position(self, value):
        self._position = value
        self.update()

    def _animate_toggle(self, checked):
        self._animation.stop()
        if not motion_enabled(self):
            self._set_position(float(checked))
            return
        self._animation.setStartValue(self._position)
        self._animation.setEndValue(float(checked))
        self._animation.start()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.translate(1, 2)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        enabled = self.isEnabled()
        amount = self._position

        def blend(off, on):
            start, end = QColor(off), QColor(on)
            return QColor.fromRgbF(
                start.redF() + (end.redF() - start.redF()) * amount,
                start.greenF() + (end.greenF() - start.greenF()) * amount,
                start.blueF() + (end.blueF() - start.blueF()) * amount,
            )

        if enabled:
            track, knob = blend("#393e54", "#b6a5ff"), blend("#aeb5cb", "#ffffff")
        else:
            track, knob = blend("#252838", "#302d42"), blend("#666b80", "#8f8a9e")
        painter.setBrush(track)
        painter.drawRoundedRect(QRectF(1, 3.5, 34, 17), 8.5, 8.5)
        painter.setBrush(knob)
        painter.drawEllipse(QRectF(3.5 + 16 * amount, 5.5, 13, 13))
        if self.hasFocus():
            painter.setPen(QPen(QColor("#d1c4ff"), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(0.5, 2.5, 35, 19), 9.5, 9.5)


def make_switch_row(
    title: str,
    subtitle: str = "",
    checked: bool = False,
    tooltip: str = "",
) -> tuple[QWidget, Switch]:
    row = QWidget()
    row.setObjectName("transparent")
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 2, 0, 2)
    layout.setSpacing(10)

    texts = QVBoxLayout()
    texts.setContentsMargins(0, 0, 0, 0)
    texts.setSpacing(1)
    title_lbl = make_label(title, "strong")
    heading = QHBoxLayout()
    heading.setSpacing(10)
    heading.addWidget(title_lbl)
    sw = Switch(checked=checked, tooltip=tooltip)
    sw.setAccessibleName(title)
    heading.addWidget(sw, alignment=Qt.AlignmentFlag.AlignVCenter)
    heading.addStretch()
    texts.addLayout(heading)
    if subtitle:
        sub_lbl = make_label(subtitle, "muted", word_wrap=True)
        texts.addWidget(sub_lbl)
    layout.addLayout(texts, 1)
    if tooltip:
        row.setToolTip(tooltip)
    return row, sw


class ClickJumpSlider(QSlider):
    """Horizontal slider that jumps directly to the clicked position and supports smooth dragging."""

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 100)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dragging = False

    def _value_at_pos(self, x: float) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderGroove,
            self,
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderHandle,
            self,
        )
        span = max(1, groove.width() - handle.width())
        pos_in_span = int(round(x)) - (groove.x() + handle.width() // 2)
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), pos_in_span, span)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.setValue(self._value_at_pos(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            self.setValue(self._value_at_pos(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setValue(self._value_at_pos(event.position().x()))
            event.accept()
            return
        super().mouseReleaseEvent(event)


class VolumeControl(QWidget):
    """Compact preview volume bar with mute toggle, slider, and percentage readout."""

    volume_changed = Signal(int)

    def __init__(self, initial: int = 80, *, show_label: bool = False, slider_width: int = 0, parent=None):
        super().__init__(parent)
        self.setObjectName("transparent")
        init_vol = max(0, min(100, int(initial)))
        self._last_nonzero = max(1, init_vol)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        if show_label:
            layout.addWidget(make_label("Volume", "muted"))

        self.mute_btn = make_button("🔊", self.toggle_mute, "iconBtn", tooltip="Mute / unmute audio")
        self.mute_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.mute_btn)

        self.slider = ClickJumpSlider()
        self.slider.setRange(0, 100)
        self.slider.setToolTip("Audio volume (0–100%)")
        if slider_width > 0:
            self.slider.setFixedWidth(slider_width)
            layout.addWidget(self.slider)
        else:
            layout.addWidget(self.slider, 1)

        self.pct_label = make_label(f"{init_vol}%", "muted")
        self.pct_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.pct_label.setFixedWidth(38)
        layout.addWidget(self.pct_label)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.set_volume(init_vol, emit=False)

    def volume(self) -> int:
        return int(self.slider.value())

    def _sync_readout(self, vol: int) -> None:
        if vol > 0:
            self._last_nonzero = vol
        self.pct_label.setText(f"{vol}%")
        if vol == 0:
            icon = "🔇"
        elif vol <= 33:
            icon = "🔈"
        elif vol <= 66:
            icon = "🔉"
        else:
            icon = "🔊"
        self.mute_btn.setText(icon)

    def set_volume(self, value: int, *, emit: bool = False) -> None:
        vol = max(0, min(100, int(value)))
        changed = self.slider.value() != vol
        self.slider.blockSignals(True)
        try:
            self.slider.setValue(vol)
        finally:
            self.slider.blockSignals(False)
        self._sync_readout(vol)
        if emit and changed:
            self.volume_changed.emit(vol)

    def toggle_mute(self) -> None:
        if self.volume() > 0:
            self.set_volume(0, emit=True)
        else:
            restore = self._last_nonzero if self._last_nonzero > 0 else 80
            self.set_volume(restore, emit=True)

    def _on_slider_changed(self, value: int) -> None:
        vol = max(0, min(100, int(value)))
        self._sync_readout(vol)
        self.volume_changed.emit(vol)


class DropPathLineEdit(QLineEdit):
    """Line edit accepting local file or folder drag-and-drop."""

    path_dropped = Signal(str)

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        if placeholder:
            self.setPlaceholderText(placeholder)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    local_path = url.toLocalFile()
                    self.setText(local_path)
                    self.path_dropped.emit(local_path)
                    event.acceptProposedAction()
                    return
        super().dropEvent(event)


def make_slider_row(
    label_text: str,
    minimum: int,
    maximum: int,
    value: int,
    step: int = 1,
    suffix: str = "",
    tooltip: str = "",
) -> tuple[QWidget, ClickJumpSlider, QLabel]:
    row = QWidget()
    row.setObjectName("transparent")
    layout = QVBoxLayout(row)
    layout.setContentsMargins(0, 2, 0, 2)
    layout.setSpacing(4)

    top = QHBoxLayout()
    top.setContentsMargins(0, 0, 0, 0)
    top.setSpacing(8)
    lbl = make_label(label_text, "muted", word_wrap=True)
    top.addWidget(lbl, 1)
    val_lbl = make_label(f"{value}{suffix}", "strong")
    val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    top.addWidget(val_lbl)
    layout.addLayout(top)

    slider = ClickJumpSlider()
    slider.setRange(minimum, maximum)
    slider.setSingleStep(max(1, step))
    slider.setPageStep(max(1, step * 5))
    slider.setValue(value)
    if tooltip:
        row.setToolTip(tooltip)
        slider.setToolTip(tooltip)

    def _on_changed(v: int) -> None:
        if step > 1 and (v - minimum) % step != 0:
            snapped = minimum + round((v - minimum) / step) * step
            snapped = max(minimum, min(maximum, snapped))
            if snapped != v:
                slider.blockSignals(True)
                slider.setValue(snapped)
                slider.blockSignals(False)
                v = snapped
        val_lbl.setText(f"{v}{suffix}")

    slider.valueChanged.connect(_on_changed)
    layout.addWidget(slider)
    return row, slider, val_lbl


def make_double_slider_row(
    label_text: str,
    minimum: float,
    maximum: float,
    value: float,
    step: float = 0.01,
    decimals: int = 2,
    suffix: str = "",
    tooltip: str = "",
) -> tuple[QWidget, ClickJumpSlider, QDoubleSpinBox]:
    row = QWidget()
    row.setObjectName("transparent")
    layout = QVBoxLayout(row)
    layout.setContentsMargins(0, 2, 0, 2)
    layout.setSpacing(4)

    top = QHBoxLayout()
    top.setContentsMargins(0, 0, 0, 0)
    top.setSpacing(8)
    lbl = make_label(label_text, "muted", word_wrap=True)
    top.addWidget(lbl, 1)

    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    if suffix:
        spin.setSuffix(suffix)
    spin.setValue(value)
    spin.setFixedWidth(96)
    top.addWidget(spin)
    layout.addLayout(top)

    scale = max(1, round(1.0 / step)) if step > 0 else 10**decimals
    slider = ClickJumpSlider()
    slider.setRange(round(minimum * scale), round(maximum * scale))
    slider.setSingleStep(1)
    slider.setValue(round(value * scale))
    if tooltip:
        row.setToolTip(tooltip)
        slider.setToolTip(tooltip)
        spin.setToolTip(tooltip)

    def _slider_to_spin(iv: int) -> None:
        fv = round(iv / scale, decimals)
        if abs(spin.value() - fv) > 1e-9:
            spin.blockSignals(True)
            spin.setValue(fv)
            spin.blockSignals(False)
            spin.valueChanged.emit(fv)

    def _spin_to_slider(fv: float) -> None:
        iv = round(fv * scale)
        if slider.value() != iv:
            slider.blockSignals(True)
            slider.setValue(iv)
            slider.blockSignals(False)

    slider.valueChanged.connect(_slider_to_spin)
    spin.valueChanged.connect(_spin_to_slider)
    layout.addWidget(slider)
    return row, slider, spin


class _DisclosureButton(QPushButton):
    angle = 0.0

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#c4b5ff"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.translate(self.width() - 13, self.height() / 2)
        p.rotate(self.angle)
        p.drawLine(-2, -4, 2, 0)
        p.drawLine(2, 0, -2, 4)
        p.end()


class CollapsibleSection(QFrame):
    """Collapsible dark-lavender subcard matching Ilaria RVC's expandable settings."""

    toggled = Signal(bool)

    def __init__(self, title: str, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("collapsibleCard")
        self._expanded = bool(expanded)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 9, 12, 9)
        outer.setSpacing(0)

        self.toggle_btn = _DisclosureButton(title)
        self.toggle_btn.setObjectName("collapseBtn")
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(self._expanded)
        self.toggle_btn.toggled.connect(self.set_expanded)
        outer.addWidget(self.toggle_btn)

        self.body = QWidget()
        self.body.setObjectName("transparent")
        self._body_layout = QVBoxLayout(self.body)
        self._body_layout.setContentsMargins(4, 12, 4, 4)
        self._body_layout.setSpacing(8)
        outer.addWidget(self.body)

        self._slide = QVariantAnimation(self)
        self._slide.setDuration(180)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._slide.valueChanged.connect(self._slide_frame)
        self._slide.finished.connect(self._settle)
        self._settle()

    def content_layout(self) -> QVBoxLayout:
        return self._body_layout

    def is_expanded(self) -> bool:
        return self._expanded

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        if self._expanded == bool(expanded):
            return
        self._slide.stop()
        self._expanded = bool(expanded)
        self.toggle_btn.setChecked(self._expanded)
        if motion_enabled(self):
            # Reverse from the current extent if another click arrives mid-transition.
            self._from_height = 0 if self.body.isHidden() else self.body.height()
            self._from_angle = self.toggle_btn.angle
            self.body.setMaximumHeight(self._from_height)
            self.body.show()
            width = self.contentsRect().width() - 24
            self._to_height = max(self.body.sizeHint().height(), self.body.heightForWidth(width)) if expanded else 0
            self._slide.setStartValue(0.0)
            self._slide.setEndValue(1.0)
            self._slide.start()
        else:
            self._settle()
        self.toggled.emit(self._expanded)

    def _slide_frame(self, t):
        self.body.setMaximumHeight(round(self._from_height + (self._to_height - self._from_height) * t))
        self.toggle_btn.angle = self._from_angle + (90 * self._expanded - self._from_angle) * t
        self.toggle_btn.update()

    def _settle(self):
        self.body.setVisible(self._expanded)
        self.body.setMaximumHeight(16777215)  # Release the layout for dynamically added controls.
        self.toggle_btn.angle = 90 * self._expanded
        self.toggle_btn.update()


def _inline_md(text: str) -> str:
    """Convert inline markdown (code, links, bold, italic) safely to HTML."""
    tokens: list[str] = []

    def _stash_code(match: re.Match) -> str:
        idx = len(tokens)
        tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`\n]+)`", _stash_code, text)

    def _stash_link(match: re.Match) -> str:
        idx = len(tokens)
        label = html.escape(match.group(1))
        url = html.escape(match.group(2), quote=True)
        tokens.append(f'<a href="{url}">{label}</a>')
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", _stash_link, text)
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*([^\*\n]+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    for idx, val in enumerate(tokens):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", val)
    return escaped


def _unescape_md_text(text: str) -> str:
    """Normalize backend Markdown-escaped strings for native Qt plain-text widgets."""
    s = re.sub(r"(?i)<br\s*/?>", "\n", str(text or ""))
    s = html.unescape(s)
    return re.sub(r"\\([\\`*_{}\[\]()!|])", r"\1", s)


def _inline_qt_rich(text: str) -> str:
    """Convert inline Markdown cleanly to Qt RichText without leaking escapes or entities."""
    s = re.sub(r"(?i)<br\s*/?>", "\n", str(text or ""))
    esc_tokens: list[str] = []
    widget_tokens: list[str] = []

    def _stash_esc_char(ch: str) -> str:
        idx = len(esc_tokens)
        esc_tokens.append(ch)
        return f"\x00ESC{idx}\x00"

    def _restore_raw_escs(fragment: str) -> str:
        for i, ch in enumerate(esc_tokens):
            fragment = fragment.replace(f"\x00ESC{i}\x00", ch)
        return html.unescape(fragment)

    s = s.replace("&#96;", _stash_esc_char("`")).replace("&#124;", _stash_esc_char("|"))
    s = re.sub(r"\\([\\`*_{}\[\]()!|])", lambda m: _stash_esc_char(m.group(1)), s)

    def _stash_code(match: re.Match) -> str:
        idx = len(widget_tokens)
        code_txt = html.escape(_restore_raw_escs(match.group(1)))
        widget_tokens.append(
            "<span style=\"background-color:#24283a;color:#d8caff;"
            "font-family:'Cascadia Mono','Consolas',monospace;\">"
            f"&nbsp;{code_txt}&nbsp;</span>"
        )
        return f"\x00WGT{idx}\x00"

    s = re.sub(r"`([^`\n]+)`", _stash_code, s)

    def _stash_link(match: re.Match) -> str:
        idx = len(widget_tokens)
        label = html.escape(_restore_raw_escs(match.group(1)))
        url = html.escape(_restore_raw_escs(match.group(2)), quote=True)
        widget_tokens.append(
            f'<a href="{url}" style="color:#b6a5ff;text-decoration:underline;">{label}</a>'
        )
        return f"\x00WGT{idx}\x00"

    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", _stash_link, s)

    s = html.unescape(s)
    escaped = html.escape(s)
    escaped = re.sub(r"\*\*([^\*\n]+?)\*\*", r'<b style="color:#f4edff;">\1</b>', escaped)
    escaped = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<i>\1</i>", escaped)
    escaped = escaped.replace("\n", "<br>")

    for i, val in enumerate(widget_tokens):
        escaped = escaped.replace(f"\x00WGT{i}\x00", val)
    for i, ch in enumerate(esc_tokens):
        escaped = escaped.replace(f"\x00ESC{i}\x00", html.escape(ch))
    return escaped


def _extract_pure_link_bar(text: str) -> list[tuple[str, str]] | None:
    """Return [(label, url), ...] if a paragraph contains only links and separators."""
    s = (text or "").strip()
    if not s or "](" not in s:
        return None
    links = [( _unescape_md_text(m.group(1)).strip(), html.unescape(m.group(2)).strip() )
             for m in re.finditer(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", s)]
    if not links:
        return None
    leftover = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", "", s)
    if re.fullmatch(r"[\s·•|,/\\\-]*", leftover or ""):
        return links
    return None


def _clear_layout_items(layout) -> None:
    """Recursively detach and schedule deletion for all child widgets and sublayouts."""
    while layout.count():
        item = layout.takeAt(0)
        child_widget = item.widget()
        if child_widget is not None:
            child_widget.setParent(None)
            child_widget.deleteLater()
            continue
        child_layout = item.layout()
        if child_layout is not None:
            _clear_layout_items(child_layout)
            child_layout.deleteLater()


def _split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def _is_table_sep(line: str) -> bool:
    cells = _split_pipe_row(line)
    if not cells:
        return False
    return all(bool(re.fullmatch(r":?-{2,}:?", c)) for c in cells)


class FluidMarkdownPanel(QWidget):
    """Native fluid info panel rendering Markdown via native QLabels, cards, tables & link buttons."""

    def __init__(self, placeholder: str = "", *, table_threshold: int = 30, parent=None):
        super().__init__(parent)
        self.setObjectName("transparent")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self._placeholder = placeholder
        self._table_threshold = int(table_threshold)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(8)
        if placeholder:
            self.set_markdown("")

    def _make_rich_label(self, rich_html: str, obj_name: str = "infoBody") -> QLabel:
        lbl = QLabel()
        lbl.setObjectName(obj_name)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setText(rich_html)
        lbl.setWordWrap(True)
        lbl.setOpenExternalLinks(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        return lbl

    def _build_table_widget(self, headers: list[str], rows: list[list[str]]) -> QWidget:
        ncols = max(1, len(headers))
        norm_rows = [(r + [""] * (ncols - len(r)))[:ncols] for r in rows]

        if len(norm_rows) > self._table_threshold:
            tbl = QTableWidget(len(norm_rows), ncols)
            tbl.setHorizontalHeaderLabels([_unescape_md_text(h) for h in headers])
            tbl.verticalHeader().setVisible(False)
            tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            tbl.setAlternatingRowColors(True)
            tbl.setWordWrap(False)
            hdr = tbl.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for c in range(1, ncols):
                hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
            for r_idx, row_vals in enumerate(norm_rows):
                for c_idx, cell_val in enumerate(row_vals):
                    tbl.setItem(r_idx, c_idx, QTableWidgetItem(_unescape_md_text(cell_val)))
            tbl.setMinimumHeight(min(380, 42 + len(norm_rows) * 28))
            tbl.setMaximumHeight(440)
            return tbl

        card = QFrame()
        card.setObjectName("infoTableCard")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        if ncols == 2:
            vlay = QVBoxLayout(card)
            vlay.setContentsMargins(0, 0, 0, 0)
            vlay.setSpacing(0)

            hframe = QFrame()
            hframe.setObjectName("infoTableHeader")
            hlay = QHBoxLayout(hframe)
            hlay.setContentsMargins(12, 7, 12, 7)
            hlay.setSpacing(14)
            hk = make_label(_unescape_md_text(headers[0]), "infoHeaderText", word_wrap=True)
            hk.setMinimumWidth(175)
            hk.setMaximumWidth(260)
            hv = make_label(_unescape_md_text(headers[1]), "infoHeaderText", word_wrap=True)
            hlay.addWidget(hk)
            hlay.addWidget(hv, 1)
            vlay.addWidget(hframe)

            total_rows = len(norm_rows)
            for idx, (k_txt, v_txt) in enumerate(norm_rows):
                is_last = idx == total_rows - 1
                base = "infoRowEven" if idx % 2 == 0 else "infoRowOdd"
                rframe = QFrame()
                rframe.setObjectName(f"{base}Last" if is_last else base)
                rlay = QHBoxLayout(rframe)
                rlay.setContentsMargins(12, 7, 12, 7)
                rlay.setSpacing(14)

                klbl = QLabel(_unescape_md_text(k_txt))
                klbl.setObjectName("infoKey")
                klbl.setTextFormat(Qt.TextFormat.PlainText)
                klbl.setWordWrap(True)
                klbl.setMinimumWidth(175)
                klbl.setMaximumWidth(260)
                klbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                klbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                klbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

                vlbl = self._make_rich_label(_inline_qt_rich(v_txt), "infoVal")
                vlbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

                rlay.addWidget(klbl)
                rlay.addWidget(vlbl, 1)
                vlay.addWidget(rframe)
            return card

        # 3+ columns: smart weighted native QGridLayout
        grid = QGridLayout(card)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)

        col_max_lens = [len(_unescape_md_text(headers[c])) for c in range(ncols)]
        for r_vals in norm_rows:
            for c, val in enumerate(r_vals):
                col_max_lens[c] = max(col_max_lens[c], len(_unescape_md_text(val)))

        for c, h_txt in enumerate(headers):
            cell = QFrame()
            cell.setObjectName("infoGridHeaderCell")
            cl = QVBoxLayout(cell)
            cl.setContentsMargins(10, 7, 10, 7)
            hlbl = make_label(_unescape_md_text(h_txt), "infoHeaderText", word_wrap=True)
            hlbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            cl.addWidget(hlbl)
            grid.addWidget(cell, 0, c)

            maxlen = col_max_lens[c]
            stretch = 3 if maxlen > 45 else (2 if maxlen > 18 else 1)
            grid.setColumnStretch(c, stretch)

        for r_idx, r_vals in enumerate(norm_rows):
            row_tone = "infoGridCellEven" if r_idx % 2 == 0 else "infoGridCellOdd"
            for c, val in enumerate(r_vals):
                cell = QFrame()
                cell.setObjectName(row_tone)
                cell.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
                cl = QVBoxLayout(cell)
                cl.setContentsMargins(10, 7, 10, 7)
                vlbl = self._make_rich_label(_inline_qt_rich(val), "infoVal")
                vlbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                cl.addWidget(vlbl)
                cl.addStretch(0)
                grid.addWidget(cell, r_idx + 1, c)
        return card

    def set_markdown(self, md_text: str) -> None:
        _clear_layout_items(self._layout)

        raw = (md_text or "").strip()
        if not raw:
            if self._placeholder:
                ph = make_label(self._placeholder, "muted", word_wrap=True)
                self._layout.addWidget(ph)
            self.updateGeometry()
            return

        if raw.lstrip().startswith("<") and ("<table" in raw or "<p>" in raw or "<h" in raw):
            self._layout.addWidget(self._make_rich_label(raw, "infoBody"))
            self.updateGeometry()
            return

        lines = raw.splitlines()
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped:
                i += 1
                continue

            # Pipe table
            if "|" in stripped and i + 1 < len(lines) and "|" in lines[i + 1] and _is_table_sep(lines[i + 1]):
                headers = _split_pipe_row(stripped)
                rows: list[list[str]] = []
                i += 2
                while i < len(lines) and "|" in lines[i].strip() and lines[i].strip():
                    rows.append(_split_pipe_row(lines[i]))
                    i += 1
                self._layout.addWidget(self._build_table_widget(headers, rows))
                continue

            # Headings
            h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
            if h_match:
                hlbl = self._make_rich_label(_inline_qt_rich(h_match.group(2)), "infoHeading")
                self._layout.addWidget(hlbl)
                i += 1
                continue

            # Horizontal rule
            if re.fullmatch(r"[-*_]{3,}", stripped):
                self._layout.addWidget(make_divider())
                i += 1
                continue

            # Unordered list
            if re.match(r"^[-*]\s+", stripped):
                while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                    item_txt = re.sub(r"^[-*]\s+", "", lines[i].strip())
                    row_l = QHBoxLayout()
                    row_l.setContentsMargins(4, 0, 0, 0)
                    row_l.setSpacing(8)
                    bullet = make_label("•", "infoBullet")
                    bullet.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                    row_l.addWidget(bullet, 0, Qt.AlignmentFlag.AlignTop)
                    row_l.addWidget(self._make_rich_label(_inline_qt_rich(item_txt), "infoBody"), 1)
                    self._layout.addLayout(row_l)
                    i += 1
                continue

            # Ordered list
            if re.match(r"^\d+\.\s+", stripped):
                num = 1
                while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                    m_ord = re.match(r"^(\d+)\.\s+(.*)$", lines[i].strip())
                    marker = f"{m_ord.group(1)}." if m_ord else f"{num}."
                    item_txt = m_ord.group(2) if m_ord else lines[i].strip()
                    row_l = QHBoxLayout()
                    row_l.setContentsMargins(4, 0, 0, 0)
                    row_l.setSpacing(8)
                    blbl = make_label(marker, "infoBullet")
                    blbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                    row_l.addWidget(blbl, 0, Qt.AlignmentFlag.AlignTop)
                    row_l.addWidget(self._make_rich_label(_inline_qt_rich(item_txt), "infoBody"), 1)
                    self._layout.addLayout(row_l)
                    num += 1
                    i += 1
                continue

            # Paragraph
            para_lines = [stripped]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (
                    not nxt
                    or re.match(r"^(#{1,4})\s+", nxt)
                    or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s+", nxt)
                    or re.fullmatch(r"[-*_]{3,}", nxt)
                    or ("|" in nxt and i + 1 < len(lines) and _is_table_sep(lines[i + 1]))
                ):
                    break
                para_lines.append(nxt)
                i += 1

            joined_para = "\n".join(para_lines)
            link_bar = _extract_pure_link_bar(joined_para)
            if link_bar:
                bar = QHBoxLayout()
                bar.setContentsMargins(0, 2, 0, 2)
                bar.setSpacing(8)
                for label, url in link_bar:
                    btn = make_button(f"{label} ↗", lambda _=False, u=url: webbrowser.open(u), "chip", tooltip=url)
                    bar.addWidget(btn)
                bar.addStretch()
                self._layout.addLayout(bar)
            else:
                self._layout.addWidget(self._make_rich_label(_inline_qt_rich(joined_para), "infoBody"))

        self.updateGeometry()


def markdown_to_dark_html(md_text: str) -> str:
    """Render Markdown headings, lists, code, links, and tables in dark-lavender HTML."""
    raw = (md_text or "").strip()
    if not raw:
        return ""

    # If the source already consists of HTML blocks (like Hardware Advisor HTML tables), wrap directly
    if raw.lstrip().startswith("<") and ("<table" in raw or "<p>" in raw or "<h" in raw):
        body_html = raw
    else:
        lines = raw.splitlines()
        out: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            # Pipe table
            if "|" in stripped and i + 1 < len(lines) and "|" in lines[i + 1] and _is_table_sep(lines[i + 1]):
                headers = _split_pipe_row(stripped)
                out.append("<table><thead><tr>")
                for h in headers:
                    out.append(f"<th>{_inline_md(h)}</th>")
                out.append("</tr></thead><tbody>")
                i += 2
                while i < len(lines) and "|" in lines[i].strip() and lines[i].strip():
                    cells = _split_pipe_row(lines[i])
                    out.append("<tr>")
                    for c in cells:
                        out.append(f"<td>{_inline_md(c)}</td>")
                    out.append("</tr>")
                    i += 1
                out.append("</tbody></table>")
                continue

            # Headings
            h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
            if h_match:
                lvl = len(h_match.group(1))
                out.append(f"<h{lvl}>{_inline_md(h_match.group(2))}</h{lvl}>")
                i += 1
                continue

            # Horizontal rule
            if re.fullmatch(r"[-*_]{3,}", stripped):
                out.append("<hr>")
                i += 1
                continue

            # Unordered list
            if re.match(r"^[-*]\s+", stripped):
                out.append("<ul>")
                while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                    item = re.sub(r"^[-*]\s+", "", lines[i].strip())
                    out.append(f"<li>{_inline_md(item)}</li>")
                    i += 1
                out.append("</ul>")
                continue

            # Ordered list
            if re.match(r"^\d+\.\s+", stripped):
                out.append("<ol>")
                while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                    item = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                    out.append(f"<li>{_inline_md(item)}</li>")
                    i += 1
                out.append("</ol>")
                continue

            # Paragraph
            para_lines = [stripped]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (
                    not nxt
                    or re.match(r"^(#{1,4})\s+", nxt)
                    or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s+", nxt)
                    or re.fullmatch(r"[-*_]{3,}", nxt)
                    or ("|" in nxt and i + 1 < len(lines) and _is_table_sep(lines[i + 1]))
                ):
                    break
                para_lines.append(nxt)
                i += 1
            out.append(f"<p>{'<br>'.join(_inline_md(p) for p in para_lines)}</p>")
        body_html = "\n".join(out)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    color: #eef0fa;
    background-color: transparent;
    font-family: 'Segoe UI', sans-serif;
    font-size: 13.5px;
    line-height: 1.55;
    margin: 4px 6px;
  }}
  h1, h2, h3, h4 {{
    color: #d8caff;
    margin: 10px 0 6px 0;
  }}
  h1 {{ font-size: 18px; }}
  h2 {{ font-size: 16px; }}
  h3 {{ font-size: 14.5px; }}
  p {{ margin: 6px 0; }}
  strong {{ color: #f4edff; }}
  a {{ color: #b6a5ff; text-decoration: underline; }}
  code {{
    background-color: #24283a;
    color: #d8caff;
    padding: 1px 5px;
    border-radius: 4px;
    font-family: 'Cascadia Mono', 'Consolas', monospace;
    font-size: 12.5px;
  }}
  ul, ol {{ margin: 6px 0 8px 18px; padding-left: 14px; }}
  li {{ margin: 3px 0; }}
  hr {{ border: none; border-top: 1px solid #2d3044; margin: 10px 0; }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin: 8px 0;
  }}
  th, td {{
    border: 1px solid #2d3044;
    padding: 6px 9px;
    text-align: left;
  }}
  th {{
    background-color: #1f2334;
    color: #d8caff;
    font-weight: 700;
  }}
  td {{
    background-color: #161927;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>"""
