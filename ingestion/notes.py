"""
Module: notes.py
Purpose: Reads recently modified Apple Notes across Ventura/Sonoma schemas.
Owned by: ANKVERSE Ingestion
Dependencies: logging, pathlib, sqlite3, time
Thread safety: Yes; runs on one source thread and opens read-only SQLite connections per cycle.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

from core.utils import log_exception, truncate
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

NOTES_DB = Path.home() / "Library" / "Group Containers" / "group.com.apple.notes" / "NoteStore.sqlite"
APPLE_EPOCH_OFFSET = 978307200.0
INITIAL_LOOKBACK_SECONDS = 86400
MAX_NOTES = 30
SNIPPET_LIMIT = 120
NOTES_IMPORTANCE = 0.75


def _apple_ts_to_unix(ts: float) -> float:
    return ts + APPLE_EPOCH_OFFSET


class NotesSource(BaseSource):
    """Apple Notes ingestion source.

    Created by IngestionPipeline and run on the ingest-notes daemon thread.
    It must not modify NoteStore.sqlite or attempt deep note body extraction;
    it only reads titles/snippets from supported schemas.
    """

    name = "notes"

    def __init__(self):
        """Initialize schema cache and lookback timestamp.

        Args:
            None.

        Returns:
            None: Source is ready for collection.

        Raises:
            None.
        """
        self._last_seen_ts = time.time() - INITIAL_LOOKBACK_SECONDS
        self._table: Optional[str] = None
        self._cols: Optional[dict] = None

    def collect(self) -> list[Episode]:
        """Read recently modified notes.

        Args:
            None.

        Returns:
            list[Episode]: One notes episode, or [] when unavailable/unchanged.

        Raises:
            None: SQLite and permission failures are logged and return [].
        """
        try:
            if not NOTES_DB.exists():
                return []
            rows = self._read_rows()
            if not rows:
                return []
            self._last_seen_ts = time.time()
            lines = self._format_rows(rows)
            if not lines:
                return []
            return [
                Episode(
                    id=None,
                    timestamp=time.time(),
                    source="notes",
                    content=f"Recently modified Apple Notes ({len(lines)}):\n" + "\n".join(lines),
                    summary=f"{len(lines)} notes modified recently",
                    tags=["notes", "writing", "ideas"],
                    importance=NOTES_IMPORTANCE,
                    metadata={"note_count": len(lines)},
                )
            ]
        except Exception as exc:
            log_exception(logger, "notes collect", exc)
            return []

    def _detect_schema(self, con: sqlite3.Connection) -> bool:
        try:
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "ZICCLOUDSYNCINGOBJECT" in tables:
                cols = {row[1] for row in con.execute("PRAGMA table_info(ZICCLOUDSYNCINGOBJECT)").fetchall()}
                self._table = "ZICCLOUDSYNCINGOBJECT"
                self._cols = {
                    "pk": "Z_PK",
                    "title": "ZTITLE1" if "ZTITLE1" in cols else "ZTITLE",
                    "snippet": "ZSNIPPET" if "ZSNIPPET" in cols else None,
                    "modified": "ZMODIFICATIONDATE1" if "ZMODIFICATIONDATE1" in cols else "ZMODIFICATIONDATE",
                }
                return True
            if "ZICNOTEDATA" in tables:
                self._table = "ZICNOTEDATA"
                self._cols = {
                    "pk": "Z_PK",
                    "title": "ZTITLE",
                    "snippet": None,
                    "modified": "ZMODIFICATIONDATE",
                }
                return True
            logger.warning("Unsupported Apple Notes schema")
            return False
        except sqlite3.Error as exc:
            logger.debug("notes schema detection: %s", exc)
            return False

    def _read_rows(self) -> list[tuple]:
        try:
            uri = f"file:{NOTES_DB}?mode=ro"
            with sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=2) as con:
                if self._table is None and not self._detect_schema(con):
                    return []
                if not self._cols or not self._table:
                    return []
                title_col = self._cols["title"]
                snippet_col = self._cols["snippet"]
                modified_col = self._cols["modified"]
                pk_col = self._cols["pk"]
                select_cols = f"{pk_col}, {title_col}"
                if snippet_col:
                    select_cols += f", {snippet_col}"
                select_cols += f", {modified_col}"
                apple_threshold = self._last_seen_ts - APPLE_EPOCH_OFFSET
                return con.execute(
                    f"SELECT {select_cols} FROM {self._table} "
                    f"WHERE {title_col} IS NOT NULL "
                    f"AND {modified_col} > ? "
                    f"ORDER BY {modified_col} DESC LIMIT ?",
                    (apple_threshold, MAX_NOTES),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.debug("notes database read: %s", exc)
            return []

    def _format_rows(self, rows: list[tuple]) -> list[str]:
        lines = []
        snippet_col = self._cols.get("snippet") if self._cols else None
        for row in rows:
            if snippet_col:
                _, title, snippet, modified_raw = row
            else:
                _, title, modified_raw = row
                snippet = None
            modified_ts = _apple_ts_to_unix(float(modified_raw or 0))
            modified_text = time.strftime("%Y-%m-%d %H:%M", time.localtime(modified_ts))
            note_line = f"• [{modified_text}] {title}"
            if snippet:
                note_line += f": {truncate(snippet, SNIPPET_LIMIT)}"
            lines.append(note_line)
        return lines
