"""
Module: ios_bridge.py
Purpose: Reads an iCloud Drive JSON bridge file written by iPhone Shortcuts.
Owned by: ANKVERSE Ingestion
Dependencies: json, logging, pathlib, time
Thread safety: Yes; runs on one iOS bridge ingestion thread with instance-local mtime state.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from core.utils import log_exception, safe_read_file
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

BRIDGE_PATH = (
    Path.home()
    / "Library"
    / "Mobile Documents"
    / "com~apple~CloudDocs"
    / "ankverse_bridge.json"
)
IOS_IMPORTANCE = 0.62
TOP_APP_LIMIT = 3


class IOSBridgeSource(BaseSource):
    """iPhone Shortcuts bridge ingestion source.

    Created by IngestionPipeline and run on the ingest-ios_bridge daemon thread.
    It must not access private iOS APIs or precise location; it only reads the
    user-authored JSON bridge file from iCloud Drive.
    """

    name = "ios"

    def __init__(self):
        """Initialize bridge file state.

        Args:
            None.

        Returns:
            None: Source is ready to read the bridge file when present.

        Raises:
            None.
        """
        self._last_read_mtime = 0.0
        self._malformed_warned = False

    def collect(self) -> list[Episode]:
        """Read the iPhone bridge JSON if it changed.

        Args:
            None.

        Returns:
            list[Episode]: One iOS episode, or [] when missing/unchanged/malformed.

        Raises:
            None: File and JSON failures are logged and return [].
        """
        try:
            if not BRIDGE_PATH.exists():
                return []
            mtime = BRIDGE_PATH.stat().st_mtime
            if mtime <= self._last_read_mtime:
                return []
            data = self._read_bridge()
            if not data:
                return []
            self._last_read_mtime = mtime
            return [self._episode(data)]
        except Exception as exc:
            log_exception(logger, "ios bridge collect", exc)
            return []

    def _read_bridge(self) -> dict:
        try:
            raw = safe_read_file(BRIDGE_PATH)
            if not raw:
                return {}
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            if not self._malformed_warned:
                logger.debug("iOS bridge JSON is not an object")
                self._malformed_warned = True
        except (OSError, json.JSONDecodeError) as exc:
            if not self._malformed_warned:
                log_exception(logger, "ios bridge JSON read", exc)
                self._malformed_warned = True
        return {}

    def _episode(self, data: dict) -> Episode:
        screen_minutes = int(data.get("screen_time_minutes") or 0)
        top_apps = data.get("top_apps") or []
        top_text = self._top_apps_text(top_apps)
        unlocks = int(data.get("last_unlocks") or 0)
        notifications = int(data.get("notifications_received") or 0)
        battery = int(data.get("battery_level") or 0)
        location = str(data.get("location_context") or "unknown")
        focus_mode = str(data.get("focus_mode") or "none")
        content = (
            f"iPhone | Screen: {screen_minutes}min | Top: {top_text} "
            f"| Unlocks: {unlocks} | Notifs: {notifications} | "
            f"Battery: {battery}% | {location} | {focus_mode}"
        )
        return Episode(
            id=None,
            timestamp=time.time(),
            source="ios",
            content=content,
            summary=f"iPhone screen {screen_minutes}m, unlocks {unlocks}, notifications {notifications}",
            tags=["ios", "iphone", location, focus_mode.lower().replace(" ", "_")],
            importance=IOS_IMPORTANCE,
            metadata={
                "bridge_timestamp": data.get("timestamp"),
                "screen_time_minutes": screen_minutes,
                "top_apps": top_apps,
                "notifications_received": notifications,
                "battery_level": battery,
                "location_context": location,
                "focus_mode": focus_mode,
                "last_unlocks": unlocks,
            },
        )

    @staticmethod
    def _top_apps_text(top_apps: list) -> str:
        items = []
        for item in top_apps[:TOP_APP_LIMIT]:
            if not isinstance(item, dict):
                continue
            app = item.get("app", "Unknown")
            minutes = int(item.get("minutes") or 0)
            items.append(f"{app} {minutes}m")
        return ", ".join(items) if items else "none"
