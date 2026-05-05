from __future__ import annotations

import math
import logging
from typing import Callable, Optional

from PyQt6.QtWidgets import QSystemTrayIcon, QMenu, QApplication
from PyQt6.QtGui import QIcon, QPixmap, QPainter, QColor, QRadialGradient, QBrush
from PyQt6.QtCore import Qt, QTimer, QPoint, QPointF, QSizeF, QRectF, pyqtSignal, QObject

logger = logging.getLogger(__name__)

ICON_SIZE = 22


def _make_icon(color: str, alpha: int = 255) -> QIcon:
    px = QPixmap(ICON_SIZE, ICON_SIZE)
    px.fill(Qt.GlobalColor.transparent)
    painter = QPainter(px)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(color)
    c.setAlpha(alpha)
    grad = QRadialGradient(QPointF(ICON_SIZE / 2, ICON_SIZE / 2), ICON_SIZE / 2)
    grad.setColorAt(0.0, c.lighter(140))
    grad.setColorAt(0.7, c)
    grad.setColorAt(1.0, c.darker(130))
    painter.setBrush(QBrush(grad))
    painter.setPen(Qt.PenStyle.NoPen)
    margin = 3
    painter.drawEllipse(
        QRectF(margin, margin, ICON_SIZE - margin * 2, ICON_SIZE - margin * 2)
    )
    painter.end()
    return QIcon(px)


_ICONS: dict = {}  # populated after QApplication is created


def _ensure_icons() -> None:
    if not _ICONS:
        _ICONS["observing"] = _make_icon("#44cc66")
        _ICONS["speaking"]  = _make_icon("#ffaa22")
        _ICONS["dnd"]       = _make_icon("#cc3333")
        _ICONS["muted"]     = _make_icon("#888888")


class TraySignals(QObject):
    show_hud_changed = pyqtSignal(bool)
    dnd_changed      = pyqtSignal(bool)
    mute_changed     = pyqtSignal(bool)
    quit_requested   = pyqtSignal()


class SystemTray(QSystemTrayIcon):
    """Menu-bar icon with pulsing state dot.

    States:
        observing — green (default, background running)
        speaking  — amber (TTS active)
        dnd       — red (do-not-disturb enabled)
        muted     — grey (mic muted)

    Signals (on .signals):
        show_hud_changed(bool)
        dnd_changed(bool)
        mute_changed(bool)
        quit_requested()
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        _ensure_icons()
        self.signals = TraySignals()

        self._state: str = "observing"
        self._hud_visible: bool = True
        self._dnd: bool = False
        self._muted: bool = False
        self._pulse_phase: float = 0.0

        self.setIcon(_ICONS["observing"])
        self.setToolTip("ANKVERSE — observing")

        self._build_menu()

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(80)
        self._pulse_timer.timeout.connect(self._pulse_tick)
        self._pulse_timer.start()

        self.activated.connect(self._on_activated)

    def _build_menu(self) -> None:
        menu = QMenu()

        self._act_hud = menu.addAction("Hide HUD")
        self._act_hud.triggered.connect(self._toggle_hud)

        self._act_dnd = menu.addAction("Enable DND")
        self._act_dnd.triggered.connect(self._toggle_dnd)

        self._act_mute = menu.addAction("Mute Mic")
        self._act_mute.triggered.connect(self._toggle_mute)

        menu.addSeparator()

        act_quit = menu.addAction("Quit ANKVERSE")
        act_quit.triggered.connect(self.signals.quit_requested.emit)

        self.setContextMenu(menu)

    def set_state(self, state: str) -> None:
        """Set icon state: 'observing', 'speaking', 'dnd', 'muted'."""
        self._state = state
        tip_map = {
            "observing": "ANKVERSE — observing",
            "speaking":  "ANKVERSE — speaking",
            "dnd":       "ANKVERSE — do not disturb",
            "muted":     "ANKVERSE — mic muted",
        }
        self.setToolTip(tip_map.get(state, "ANKVERSE"))

    def _pulse_tick(self) -> None:
        self._pulse_phase = (self._pulse_phase + 0.15) % (2 * math.pi)
        alpha = int(200 + 55 * math.sin(self._pulse_phase))
        base = "dnd" if self._dnd else ("muted" if self._muted else self._state)
        px = QPixmap(ICON_SIZE, ICON_SIZE)
        px.fill(Qt.GlobalColor.transparent)
        painter = QPainter(px)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color_map = {
            "observing": "#44cc66",
            "speaking":  "#ffaa22",
            "dnd":       "#cc3333",
            "muted":     "#888888",
        }
        c = QColor(color_map.get(base, "#44cc66"))
        c.setAlpha(alpha)
        grad = QRadialGradient(QPointF(ICON_SIZE / 2, ICON_SIZE / 2), ICON_SIZE / 2)
        grad.setColorAt(0.0, c.lighter(140))
        grad.setColorAt(0.7, c)
        grad.setColorAt(1.0, c.darker(130))
        painter.setBrush(QBrush(grad))
        painter.setPen(Qt.PenStyle.NoPen)
        m = 3
        painter.drawEllipse(QRectF(m, m, ICON_SIZE - m * 2, ICON_SIZE - m * 2))
        painter.end()
        self.setIcon(QIcon(px))

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self._toggle_hud()

    def _toggle_hud(self) -> None:
        self._hud_visible = not self._hud_visible
        self._act_hud.setText("Hide HUD" if self._hud_visible else "Show HUD")
        self.signals.show_hud_changed.emit(self._hud_visible)

    def _toggle_dnd(self) -> None:
        self._dnd = not self._dnd
        self._act_dnd.setText("Disable DND" if self._dnd else "Enable DND")
        if self._dnd:
            self._state = "dnd"
        else:
            self._state = "observing"
        self.signals.dnd_changed.emit(self._dnd)

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        self._act_mute.setText("Unmute Mic" if self._muted else "Mute Mic")
        if not self._dnd:
            self._state = "muted" if self._muted else "observing"
        self.signals.mute_changed.emit(self._muted)
