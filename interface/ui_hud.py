from __future__ import annotations

import logging
import time
from typing import Optional

from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFrame, QSizePolicy, QApplication,
)
from PyQt6.QtCore import (
    Qt, QTimer, QPropertyAnimation, QEasingCurve,
    pyqtSignal, QObject, QRect,
)
from PyQt6.QtGui import (
    QColor, QPalette, QFont, QPainter, QPen, QBrush, QPaintEvent,
)

logger = logging.getLogger(__name__)

HUD_WIDTH        = 360
HUD_HEIGHT       = 175
HUD_MARGIN       = 20          # px from screen edge
FADE_AFTER_S     = 30.0        # utterance text fades after this many seconds
SLIDE_DURATION   = 400         # ms for slide-in animation
SPEAK_PULSE_MS   = 120         # amber border pulse interval when speaking

EMOTION_ICONS = {
    "focused":      "🎯",
    "concentrating":"🎯",
    "calm":         "😌",
    "neutral":      "😐",
    "stressed":     "😤",
    "frustrated":   "😠",
    "tired":        "😴",
    "confused":     "🤔",
    "happy":        "😊",
    "distracted":   "😵",
    "absent":       "⬜",
    "away":         "⬜",
}

STYLE_BASE = """
QWidget#hud {
    background-color: rgba(18, 18, 22, 220);
    border: 1.5px solid rgba(80, 80, 100, 160);
    border-radius: 12px;
}
QLabel {
    color: #d0d0e0;
    background: transparent;
}
QLabel#title {
    color: #ffffff;
    font-weight: 600;
}
QLabel#dim {
    color: #888899;
    font-size: 11px;
}
QLabel#utterance {
    color: #c8c8de;
    font-size: 12px;
    font-style: italic;
}
QPushButton {
    background-color: rgba(60, 60, 80, 180);
    color: #aaaacc;
    border: 1px solid rgba(100, 100, 140, 120);
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 11px;
}
QPushButton:checked {
    background-color: rgba(180, 60, 60, 200);
    color: #ffffff;
}
QPushButton:hover {
    background-color: rgba(80, 80, 110, 200);
}
"""

STYLE_SPEAKING = """
QWidget#hud {
    background-color: rgba(18, 18, 22, 220);
    border: 1.5px solid rgba(255, 170, 34, 200);
    border-radius: 12px;
}
"""


class HUDSignals(QObject):
    """Thread-safe signal bridge for updating the HUD from background threads."""
    update_emotion    = pyqtSignal(str)        # state string
    update_app        = pyqtSignal(str, float) # app name, minutes on task
    update_utterance  = pyqtSignal(str)        # last ANKVERSE spoken text
    set_listening     = pyqtSignal(bool)       # VAD active
    set_speaking      = pyqtSignal(bool)       # TTS active
    set_muted         = pyqtSignal(bool)
    set_dnd           = pyqtSignal(bool)


class HUD(QWidget):
    """Floating always-on-top HUD docked to bottom-right.

    Never steals focus.  Semi-transparent.  Slides in on launch.

    External code updates it via HUD.signals (a HUDSignals instance),
    emitting signals from any thread.
    """

    def __init__(self):
        super().__init__()
        self.signals = HUDSignals()

        self._emotion: str = "😐 neutral"
        self._app: str = "—"
        self._task_minutes: float = 0.0
        self._session_start: float = time.time()
        self._last_utterance: str = ""
        self._utterance_ts: float = 0.0
        self._listening: bool = False
        self._speaking: bool = False
        self._muted: bool = False
        self._dnd: bool = False
        self._speak_border: bool = False

        self._setup_window()
        self._build_ui()
        self._connect_signals()
        self._start_timers()
        self._slide_in()

    def _setup_window(self) -> None:
        self.setObjectName("hud")
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(HUD_WIDTH, HUD_HEIGHT)

        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            x = geo.right() - HUD_WIDTH - HUD_MARGIN
            y = geo.bottom() - HUD_HEIGHT - HUD_MARGIN
            self.move(x, y)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(5)

        # ── row 1: emotion + app ──────────────────────────────────────────────
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self._lbl_emotion = QLabel("😐 neutral")
        self._lbl_emotion.setObjectName("title")
        f = self._lbl_emotion.font()
        f.setPointSize(13)
        self._lbl_emotion.setFont(f)

        self._lbl_app = QLabel("—")
        self._lbl_app.setObjectName("dim")
        self._lbl_app.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        row1.addWidget(self._lbl_emotion)
        row1.addStretch()
        row1.addWidget(self._lbl_app)
        root.addLayout(row1)

        # ── row 2: session + listening dot ───────────────────────────────────
        row2 = QHBoxLayout()
        self._lbl_session = QLabel("Session: 0m")
        self._lbl_session.setObjectName("dim")

        self._lbl_listen = QLabel("● listening")
        self._lbl_listen.setObjectName("dim")
        self._lbl_listen.setStyleSheet("color: #44cc88; font-size: 11px;")
        self._lbl_listen.setVisible(False)

        row2.addWidget(self._lbl_session)
        row2.addStretch()
        row2.addWidget(self._lbl_listen)
        root.addLayout(row2)

        # ── divider ───────────────────────────────────────────────────────────
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: rgba(100,100,130,80);")
        root.addWidget(line)

        # ── utterance text ────────────────────────────────────────────────────
        self._lbl_utterance = QLabel("")
        self._lbl_utterance.setObjectName("utterance")
        self._lbl_utterance.setWordWrap(True)
        self._lbl_utterance.setMaximumHeight(48)
        self._lbl_utterance.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        root.addWidget(self._lbl_utterance)

        root.addStretch()

        # ── row 3: buttons ────────────────────────────────────────────────────
        row3 = QHBoxLayout()
        row3.setSpacing(6)

        self._btn_mute = QPushButton("🎤 Mute")
        self._btn_mute.setCheckable(True)
        self._btn_mute.setFixedHeight(24)
        self._btn_mute.toggled.connect(self._on_mute_toggled)

        self._btn_dnd = QPushButton("🔕 DND")
        self._btn_dnd.setCheckable(True)
        self._btn_dnd.setFixedHeight(24)
        self._btn_dnd.toggled.connect(self._on_dnd_toggled)

        row3.addWidget(self._btn_mute)
        row3.addWidget(self._btn_dnd)
        row3.addStretch()
        root.addLayout(row3)

        self.setStyleSheet(STYLE_BASE)

    def _connect_signals(self) -> None:
        s = self.signals
        s.update_emotion.connect(self._on_emotion)
        s.update_app.connect(self._on_app)
        s.update_utterance.connect(self._on_utterance)
        s.set_listening.connect(self._on_listening)
        s.set_speaking.connect(self._on_speaking)
        s.set_muted.connect(self._on_muted)
        s.set_dnd.connect(self._on_dnd)

    def _start_timers(self) -> None:
        # Session clock — tick every 30s
        self._session_timer = QTimer(self)
        self._session_timer.setInterval(30_000)
        self._session_timer.timeout.connect(self._tick_session)
        self._session_timer.start()

        # Utterance fade — check every 5s
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(5_000)
        self._fade_timer.timeout.connect(self._tick_fade)
        self._fade_timer.start()

        # Listening dot pulse
        self._listen_pulse_phase: float = 0.0
        self._listen_timer = QTimer(self)
        self._listen_timer.setInterval(600)
        self._listen_timer.timeout.connect(self._tick_listen_pulse)
        self._listen_timer.start()

        # Speaking border flash
        self._speak_border_timer = QTimer(self)
        self._speak_border_timer.setInterval(SPEAK_PULSE_MS)
        self._speak_border_timer.timeout.connect(self._tick_speak_border)

    def _slide_in(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            self.show()
            return
        geo = screen.availableGeometry()
        end_x = geo.right() - HUD_WIDTH - HUD_MARGIN
        end_y = geo.bottom() - HUD_HEIGHT - HUD_MARGIN
        start_y = geo.bottom() + 20

        self.move(end_x, start_y)
        self.setWindowOpacity(0.0)
        self.show()

        self._anim = QPropertyAnimation(self, b"geometry")
        self._anim.setDuration(SLIDE_DURATION)
        self._anim.setStartValue(QRect(end_x, start_y, HUD_WIDTH, HUD_HEIGHT))
        self._anim.setEndValue(QRect(end_x, end_y, HUD_WIDTH, HUD_HEIGHT))
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.start()

        self._opacity_anim = QPropertyAnimation(self, b"windowOpacity")
        self._opacity_anim.setDuration(SLIDE_DURATION)
        self._opacity_anim.setStartValue(0.0)
        self._opacity_anim.setEndValue(0.88)
        self._opacity_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._opacity_anim.start()

    # ── signal handlers ───────────────────────────────────────────────────────

    def _on_emotion(self, state: str) -> None:
        icon = EMOTION_ICONS.get(state.lower(), "😐")
        self._lbl_emotion.setText(f"{icon} {state}")

    def _on_app(self, app: str, minutes: float) -> None:
        self._app = app
        self._task_minutes = minutes
        self._lbl_app.setText(f"{app}  {minutes:.0f}m" if app else "—")

    def _on_utterance(self, text: str) -> None:
        self._last_utterance = text
        self._utterance_ts = time.time()
        # Trim for display
        display = text[:120] + "…" if len(text) > 120 else text
        self._lbl_utterance.setText(f'"{display}"')
        self._lbl_utterance.setStyleSheet("color: #c8c8de; font-size: 12px; font-style: italic;")

    def _on_listening(self, active: bool) -> None:
        self._listening = active
        self._lbl_listen.setVisible(active)

    def _on_speaking(self, active: bool) -> None:
        self._speaking = active
        if active:
            self.setStyleSheet(STYLE_SPEAKING)
            self._speak_border_timer.start()
        else:
            self._speak_border_timer.stop()
            self.setStyleSheet(STYLE_BASE)

    def _on_muted(self, muted: bool) -> None:
        self._muted = muted
        self._btn_mute.setChecked(muted)
        self._btn_mute.setText("🔇 Muted" if muted else "🎤 Mute")

    def _on_dnd(self, dnd: bool) -> None:
        self._dnd = dnd
        self._btn_dnd.setChecked(dnd)

    def _on_mute_toggled(self, checked: bool) -> None:
        self.signals.set_muted.emit(checked)

    def _on_dnd_toggled(self, checked: bool) -> None:
        self.signals.set_dnd.emit(checked)

    # ── timers ────────────────────────────────────────────────────────────────

    def _tick_session(self) -> None:
        elapsed = time.time() - self._session_start
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        if h:
            self._lbl_session.setText(f"Session: {h}h {m}m")
        else:
            self._lbl_session.setText(f"Session: {m}m")

    def _tick_fade(self) -> None:
        if self._utterance_ts and time.time() - self._utterance_ts > FADE_AFTER_S:
            self._lbl_utterance.setStyleSheet(
                "color: rgba(150,150,180,80); font-size: 12px; font-style: italic;"
            )

    def _tick_listen_pulse(self) -> None:
        if not self._listening:
            return
        self._listen_pulse_phase = 1 - self._listen_pulse_phase
        color = "#44cc88" if self._listen_pulse_phase else "#228844"
        self._lbl_listen.setStyleSheet(f"color: {color}; font-size: 11px;")

    def _tick_speak_border(self) -> None:
        self._speak_border = not self._speak_border
        if self._speak_border:
            self.setStyleSheet(STYLE_SPEAKING)
        else:
            self.setStyleSheet(STYLE_BASE)

    # ── close guard ───────────────────────────────────────────────────────────

    def closeEvent(self, event) -> None:
        event.ignore()
        self.hide()
