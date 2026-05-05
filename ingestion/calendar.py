"""
Module: calendar.py
Purpose: Reads upcoming Apple Calendar events and stores schedule context episodes.
Owned by: ANKVERSE Ingestion
Dependencies: logging, subprocess, time
Thread safety: Yes; runs on one calendar ingestion thread with instance-local dedupe state.
"""
from __future__ import annotations

import logging
import subprocess
import time

from core.utils import log_exception
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

SUBPROCESS_TIMEOUT_SECONDS = 30
LOOKAHEAD_DAYS = 7
MAX_EVENT_LINES = 30
CALENDAR_IMPORTANCE = 0.7

APPLESCRIPT = f"""
tell application "Calendar"
    set lookahead to {LOOKAHEAD_DAYS} * 24 * 60 * 60
    set startDate to current date
    set endDate to startDate + lookahead
    set output to ""
    repeat with aCal in calendars
        try
            set theEvents to (every event of aCal whose start date >= startDate and start date <= endDate)
            repeat with anEvent in theEvents
                try
                    set evTitle to summary of anEvent
                    set evStart to start date of anEvent as string
                    set output to output & evStart & " | " & evTitle & linefeed
                end try
            end repeat
        end try
    end repeat
    return output
end tell
"""


class CalendarSource(BaseSource):
    """Apple Calendar ingestion source.

    Created by IngestionPipeline and run on the ingest-calendar daemon thread.
    It must not modify calendars or block beyond the AppleScript timeout.
    """

    name = "calendar"

    def __init__(self):
        """Initialize calendar digest dedupe state.

        Args:
            None.

        Returns:
            None: Source is ready for collection.

        Raises:
            None.
        """
        self._last_digest = ""

    def collect(self) -> list[Episode]:
        """Read upcoming calendar events.

        Args:
            None.

        Returns:
            list[Episode]: One calendar episode, or [] when unchanged/unavailable.

        Raises:
            None: AppleScript failures are logged and return [].
        """
        try:
            raw = self._read_calendar()
            if not raw or raw == self._last_digest:
                return []
            self._last_digest = raw
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            content = (
                f"Upcoming calendar events (next {LOOKAHEAD_DAYS} days):\n"
                + "\n".join(lines[:MAX_EVENT_LINES])
            )
            return [
                Episode(
                    id=None,
                    timestamp=time.time(),
                    source="calendar",
                    content=content,
                    summary=f"{len(lines)} events in the next {LOOKAHEAD_DAYS} days",
                    tags=["calendar", "schedule"],
                    importance=CALENDAR_IMPORTANCE,
                    metadata={"event_count": len(lines)},
                )
            ]
        except Exception as exc:
            log_exception(logger, "calendar collect", exc)
            return []

    def _read_calendar(self) -> str:
        try:
            result = subprocess.run(
                ["osascript", "-e", APPLESCRIPT],
                capture_output=True,
                text=True,
                timeout=SUBPROCESS_TIMEOUT_SECONDS,
                check=False,
            )
            if result.returncode != 0:
                err = result.stderr.strip()
                if "not authorized" in err.lower() or "access" in err.lower() or "permission" in err.lower():
                    logger.debug("calendar access denied")
                else:
                    logger.debug("calendar AppleScript error: %s", err or f"exit {result.returncode}")
                return ""
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            logger.debug("calendar AppleScript timed out")
            return ""
        except OSError as exc:
            logger.debug("calendar AppleScript OS error: %s", exc)
            return ""
        except Exception as exc:
            logger.debug("calendar AppleScript unavailable: %s", exc)
            return ""
