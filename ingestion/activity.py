"""
Module: activity.py
Purpose: Samples the frontmost macOS app and summarizes productive versus distracting time.
Owned by: ANKVERSE Ingestion
Dependencies: collections, logging, subprocess, time, typing
Thread safety: Yes; runs on one activity ingestion thread with instance-local session state.
"""
from __future__ import annotations

import logging
import subprocess
import time
from collections import deque
from typing import Optional

from core.utils import human_duration, log_exception
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

SUBPROCESS_TIMEOUT_SECONDS = 10
MIN_SESSION_SECONDS = 60
COMPLETED_SESSION_LIMIT = 100
DEFAULT_POLL_INTERVAL_SECONDS = 10.0
DEFAULT_COLLECT_INTERVAL_SECONDS = 300.0
PRODUCTIVE_IMPORTANCE = 0.65
DISTRACTION_IMPORTANCE = 0.7
DEFAULT_IMPORTANCE = 0.5
DISTRACTION_TOTAL_THRESHOLD_SECONDS = 300
PRODUCTIVE_SESSION_THRESHOLD_SECONDS = 1200

ACTIVE_APP_SCRIPT = """
tell application "System Events"
    set frontApp to name of first application process whose frontmost is true
    set frontWindow to ""
    try
        tell process frontApp
            set frontWindow to name of front window
        end tell
    end try
    return frontApp & "|||" & frontWindow
end tell
"""

BROWSER_URL_SCRIPT = """
tell application "System Events"
    set frontApp to name of first application process whose frontmost is true
end tell
if frontApp is "Safari" then
    tell application "Safari"
        try
            return URL of front document
        end try
    end tell
else if frontApp is "Google Chrome" then
    tell application "Google Chrome"
        try
            return URL of active tab of front window
        end try
    end tell
else if frontApp is "Arc" then
    tell application "Arc"
        try
            return URL of active tab of front window
        end try
    end tell
end if
return ""
"""

PRODUCTIVE_APPS = {
    "Xcode", "Visual Studio Code", "Code", "PyCharm", "IntelliJ IDEA", "Sublime Text",
    "Nova", "BBEdit", "Vim", "Terminal", "iTerm2", "Obsidian", "Notion", "Bear",
    "Typora", "Figma", "Sketch", "Linear", "Jira", "GitHub Desktop", "Fork",
    "SourceTree", "Jupyter", "RStudio", "MATLAB",
}

DISTRACTION_APPS = {
    "YouTube", "Netflix", "Spotify", "Messages", "WhatsApp", "Telegram", "Discord",
    "Twitter", "X", "Instagram", "TikTok", "Reddit", "Facebook", "Mail",
}

BROWSER_APPS = {"Safari", "Google Chrome", "Arc", "Firefox"}


def _run_script(script: str) -> Optional[str]:
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0:
            logger.debug("activity AppleScript error: %s", result.stderr.strip())
            return None
        output = result.stdout.strip()
        return output or None
    except subprocess.TimeoutExpired as exc:
        log_exception(logger, "activity AppleScript", exc)
    except OSError as exc:
        log_exception(logger, "activity AppleScript", exc)
    except Exception as exc:
        log_exception(logger, "activity AppleScript", exc)
    return None


class AppSession:
    """Represents continuous time spent in one app.

    Created when the frontmost app changes and retained until a later app
    switch or source reset. It must not perform subprocess calls or memory
    writes; it is only a lightweight timing record.
    """

    __slots__ = ("app", "window", "start_ts", "last_seen_ts")

    def __init__(self, app: str, window: str, ts: float):
        """Initialize one app session.

        Args:
            app: Frontmost app name.
            window: Frontmost window title.
            ts: Start timestamp.

        Returns:
            None: Session starts at ts.

        Raises:
            None.
        """
        self.app = app
        self.window = window
        self.start_ts = ts
        self.last_seen_ts = ts

    @property
    def duration(self) -> float:
        """Return current session duration.

        Args:
            None.

        Returns:
            float: Seconds between start and last seen.

        Raises:
            None.
        """
        return self.last_seen_ts - self.start_ts


class ActivitySource(BaseSource):
    """Frontmost app activity ingestion source.

    Created by IngestionPipeline and run on the ingest-activity daemon thread.
    It must not OCR, use camera/audio, or write memory directly; it only emits
    bounded app usage summaries.
    """

    name = "activity"

    def __init__(self):
        """Initialize activity session state.

        Args:
            None.

        Returns:
            None: Source is ready for polling and collection.

        Raises:
            None.
        """
        self._current: Optional[AppSession] = None
        self._completed: deque[AppSession] = deque(maxlen=COMPLETED_SESSION_LIMIT)
        self._switch_count = 0
        self._window_start = time.time()
        self._poll_interval = DEFAULT_POLL_INTERVAL_SECONDS
        self._last_collect_ts = 0.0
        self._collect_interval = DEFAULT_COLLECT_INTERVAL_SECONDS

    def poll(self) -> None:
        """Sample the frontmost app once.

        Args:
            None.

        Returns:
            None: Internal session state is updated.

        Raises:
            None: AppleScript failures are logged and skipped.
        """
        try:
            app, window, _ = self._sample()
            if app is None:
                return
            ts = time.time()
            if self._current is None or self._current.app != app:
                if self._current is not None and self._current.duration >= MIN_SESSION_SECONDS:
                    self._completed.append(self._current)
                self._current = AppSession(app, window or "", ts)
                self._switch_count += 1
                return
            self._current.last_seen_ts = ts
            if window:
                self._current.window = window
        except Exception as exc:
            log_exception(logger, "activity poll", exc)

    def collect(self) -> list[Episode]:
        """Return a periodic app usage episode.

        Args:
            None.

        Returns:
            list[Episode]: One activity episode, or [] when no sessions exist.

        Raises:
            None: Sampling and aggregation failures are logged and return [].
        """
        try:
            now = time.time()
            window_seconds = now - self._window_start
            self.poll()
            sessions = self._sessions_since(self._window_start)
            if not sessions:
                return []
            app_time = self._aggregate_app_time(sessions)
            total = sum(app_time.values()) or 1.0
            top = sorted(app_time.items(), key=lambda item: -item[1])
            productive_time = sum(duration for app, duration in app_time.items() if app in PRODUCTIVE_APPS)
            distraction_time = sum(duration for app, duration in app_time.items() if app in DISTRACTION_APPS)
            top_app = top[0][0] if top else "unknown"
            episode = self._episode(now, window_seconds, top, productive_time, distraction_time, top_app, total)
            self._reset_window(now)
            return [episode]
        except Exception as exc:
            log_exception(logger, "activity collect", exc)
            return []

    def _sample(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        raw = _run_script(ACTIVE_APP_SCRIPT)
        if not raw or "|||" not in raw:
            return None, None, None
        app, window = raw.split("|||", 1)
        app = app.strip() or None
        window = window.strip() or None
        url = _run_script(BROWSER_URL_SCRIPT) if app in BROWSER_APPS else None
        return app, window, url

    def _sessions_since(self, cutoff: float) -> list[AppSession]:
        sessions = [session for session in self._completed if session.last_seen_ts >= cutoff]
        if self._current and self._current.duration > 0:
            sessions.append(self._current)
        return sessions

    @staticmethod
    def _aggregate_app_time(sessions: list[AppSession]) -> dict[str, float]:
        app_time: dict[str, float] = {}
        for session in sessions:
            app_time[session.app] = app_time.get(session.app, 0.0) + session.duration
        return app_time

    def _episode(
        self,
        now: float,
        window_seconds: float,
        top: list[tuple[str, float]],
        productive_time: float,
        distraction_time: float,
        top_app: str,
        total: float,
    ) -> Episode:
        lines = []
        for app, duration in top[:8]:
            pct = duration / total * 100
            tag = ""
            if app in PRODUCTIVE_APPS:
                tag = " [productive]"
            elif app in DISTRACTION_APPS:
                tag = " [distraction]"
            lines.append(f"  {app:<30} {duration / 60:.1f}m  {pct:.0f}%{tag}")

        content = (
            f"App usage (last {human_duration(window_seconds)}):\n"
            + "\n".join(lines)
            + f"\n\nContext switches: {self._switch_count}"
            + f"\nProductive time: {productive_time / 60:.1f}m"
            + f"\nDistraction time: {distraction_time / 60:.1f}m"
        )
        return Episode(
            id=None,
            timestamp=now,
            source="activity",
            content=content,
            summary=(
                f"Primary app: {top_app} | Productive: {productive_time / 60:.0f}m | "
                f"Distracted: {distraction_time / 60:.0f}m | Switches: {self._switch_count}"
            ),
            tags=["activity", "apps", top_app.lower().replace(" ", "_")],
            importance=self._importance(productive_time, distraction_time, total),
            metadata={
                "top_app": top_app,
                "productive_minutes": round(productive_time / 60, 1),
                "distraction_minutes": round(distraction_time / 60, 1),
                "context_switches": self._switch_count,
                "window_minutes": round(window_seconds / 60, 1),
                "app_breakdown": {app: round(duration / 60, 1) for app, duration in top[:10]},
            },
        )

    @staticmethod
    def _importance(productive_time: float, distraction_time: float, total: float) -> float:
        if distraction_time > productive_time and total > DISTRACTION_TOTAL_THRESHOLD_SECONDS:
            return DISTRACTION_IMPORTANCE
        if productive_time > PRODUCTIVE_SESSION_THRESHOLD_SECONDS:
            return PRODUCTIVE_IMPORTANCE
        return DEFAULT_IMPORTANCE

    def _reset_window(self, now: float) -> None:
        self._window_start = now
        self._switch_count = 0
        self._completed.clear()
