"""
Module: anomaly.py
Purpose: Detects unusual behavioural patterns from the live observation stream
         and fires a mentor callback immediately when one is found.

Anomalies detected:
  - No break for 6+ hours  (no 'absent' or 'away' camera state)
  - 3+ distraction spikes in a single day  (activity.distraction > productive)
  - Sustained stress or tiredness from camera for 20+ consecutive minutes
  - App-switching rate exceeds 8 switches per 5-minute window  (scatter brain)

Each anomaly type has an individual cooldown so it can't fire more than once
per hour per type — preventing spam without missing real issues.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from typing import Callable, Optional

from core.utils import log_exception

logger = logging.getLogger(__name__)

# Thresholds
NO_BREAK_HOURS         = 6.0       # fire if no break detected in this many hours
DISTRACTION_SPIKES_DAY = 3         # fire if this many distraction-heavy episodes in one day
STRESS_SUSTAINED_MIN   = 20.0      # fire if camera shows stress/tired for this many minutes
APP_SWITCH_BURST_N     = 8         # fire if this many app switches in APP_SWITCH_WINDOW_S
APP_SWITCH_WINDOW_S    = 300       # 5-minute window for switch rate

ANOMALY_COOLDOWN_S     = 3600      # 1 hour per anomaly type


class AnomalyDetector:
    """Stateful detector that consumes ingested episodes and fires a callback.

    Created by the Daemon, updated via push_episode() every time Brain ingests
    an episode, and cleared on process restart (state is in-memory only).
    """

    def __init__(self, on_anomaly: Optional[Callable[[str], None]] = None):
        self._cb = on_anomaly
        # Last time each anomaly type fired (epoch seconds)
        self._last_fired: dict[str, float] = defaultdict(float)

        # ── break tracking ────────────────────────────────────────────────────
        # Wall-clock time of last detected 'away' or 'absent' camera state
        self._last_break_ts: float = time.time()

        # ── distraction tracking ──────────────────────────────────────────────
        # Count of distraction-heavy activity episodes today
        self._distraction_count: int = 0
        self._distraction_day: str = ""  # YYYY-MM-DD

        # ── camera stress tracking ────────────────────────────────────────────
        # Contiguous stress/tired camera observations and their start time
        self._stress_start_ts: Optional[float] = None
        self._stress_states = {"stressed", "tired", "frustrated", "overwhelmed"}

        # ── app switch tracking ───────────────────────────────────────────────
        # Recent app-switch timestamps in a sliding window
        self._switch_times: deque[float] = deque()

    def set_callback(self, cb: Callable[[str], None]) -> None:
        self._cb = cb

    def push_episode(self, episode) -> None:
        """Process one new episode.  Call immediately after brain.ingest()."""
        try:
            src = getattr(episode, "source", "")
            meta = getattr(episode, "metadata", {}) or {}
            ts = getattr(episode, "timestamp", time.time())

            if src == "camera":
                self._handle_camera(meta, ts)
            elif src == "activity":
                self._handle_activity(meta, ts)

            self._check_no_break(ts)
        except Exception as exc:
            log_exception(logger, "anomaly push_episode", exc)

    # ── source handlers ───────────────────────────────────────────────────────

    def _handle_camera(self, meta: dict, ts: float) -> None:
        state = meta.get("emotional_state", "").lower()
        attention = meta.get("attention", "").lower()

        # Break detection: any 'absent' / 'away' / 'not_present' resets the clock
        if state in ("absent", "away", "not present", "not_present") or "absent" in attention:
            self._last_break_ts = ts
            self._stress_start_ts = None
            return

        # Stress duration tracking
        if state in self._stress_states:
            if self._stress_start_ts is None:
                self._stress_start_ts = ts
            else:
                duration_min = (ts - self._stress_start_ts) / 60.0
                if duration_min >= STRESS_SUSTAINED_MIN:
                    self._fire(
                        "sustained_stress",
                        f"[ANKVERSE] You've been {state} for {duration_min:.0f} minutes straight. "
                        f"What's the actual source of this pressure? Name it.",
                    )
                    # Reset so we don't fire again until it resolves and returns
                    self._stress_start_ts = ts
        else:
            self._stress_start_ts = None

    def _handle_activity(self, meta: dict, ts: float) -> None:
        productive = meta.get("productive_minutes", 0.0)
        distraction = meta.get("distraction_minutes", 0.0)
        switches = meta.get("context_switches", 0)

        # App-switch burst detection
        now = time.time()
        self._switch_times.append(now)
        # Prune entries outside the window
        while self._switch_times and now - self._switch_times[0] > APP_SWITCH_WINDOW_S:
            self._switch_times.popleft()
        if len(self._switch_times) >= APP_SWITCH_BURST_N:
            self._fire(
                "app_switch_burst",
                f"[ANKVERSE] {len(self._switch_times)} app switches in the last 5 minutes. "
                "That's not multitasking — it's scatter. Pick one thing.",
            )

        # Distraction spike for today
        today = time.strftime("%Y-%m-%d", time.localtime(ts))
        if today != self._distraction_day:
            self._distraction_count = 0
            self._distraction_day = today

        total = productive + distraction
        if total > 5.0 and distraction > productive:
            self._distraction_count += 1
            if self._distraction_count >= DISTRACTION_SPIKES_DAY:
                self._fire(
                    "distraction_spikes",
                    f"[ANKVERSE] Third distraction-heavy window today. "
                    f"Total distraction time: {distraction:.0f} min this block. "
                    "What are you avoiding?",
                )

    def _check_no_break(self, ts: float) -> None:
        hours_since_break = (ts - self._last_break_ts) / 3600.0
        if hours_since_break >= NO_BREAK_HOURS:
            self._fire(
                "no_break",
                f"[ANKVERSE] {hours_since_break:.1f} hours without a detectable break. "
                "Step away for 10 minutes. Your next session will be sharper.",
            )

    # ── firing logic ──────────────────────────────────────────────────────────

    def _fire(self, anomaly_type: str, message: str) -> None:
        now = time.time()
        last = self._last_fired[anomaly_type]
        if now - last < ANOMALY_COOLDOWN_S:
            return
        self._last_fired[anomaly_type] = now
        logger.info("Anomaly detected: %s", anomaly_type)
        if self._cb:
            try:
                self._cb(message)
            except Exception as exc:
                log_exception(logger, "anomaly callback", exc)

    def summary(self) -> dict:
        """Return current detector state for /status display."""
        now = time.time()
        return {
            "hours_since_break": round((now - self._last_break_ts) / 3600, 1),
            "distraction_spikes_today": self._distraction_count,
            "stress_duration_min": round((now - self._stress_start_ts) / 60, 1)
                if self._stress_start_ts else 0,
            "recent_app_switches": len(self._switch_times),
        }
