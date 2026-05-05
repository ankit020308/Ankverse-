"""
Module: messages.py
Purpose: Reads recent Apple Messages rows and converts them into communication episodes.
Owned by: ANKVERSE Ingestion
Dependencies: logging, pathlib, sqlite3, time
Thread safety: Yes; runs on one source thread and opens a fresh read-only SQLite connection per cycle.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

from core.utils import log_exception, truncate
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

CHAT_DB = Path.home() / "Library" / "Messages" / "chat.db"
MAX_MESSAGES = 50
MESSAGE_TEXT_LIMIT = 200
MESSAGES_IMPORTANCE = 0.65


class MessagesSource(BaseSource):
    """Apple Messages ingestion source.

    Created by IngestionPipeline and run on the ingest-messages daemon thread.
    It must never write to chat.db or retain full conversation databases; it
    only reads bounded recent message text into one summary episode per cycle.
    """

    name = "messages"

    def __init__(self):
        """Initialize row cursor state.

        Args:
            None.

        Returns:
            None: Source starts from row id 0.

        Raises:
            None.
        """
        self._last_rowid = 0

    def collect(self) -> list[Episode]:
        """Read new Apple Messages rows.

        Args:
            None.

        Returns:
            list[Episode]: One messages episode, or [] when no new messages exist.

        Raises:
            None: Database and permission failures are logged and return [].
        """
        try:
            if not CHAT_DB.exists():
                return []

            rows = self._read_rows()
            if not rows:
                return []
            self._last_rowid = int(rows[-1][0])
            lines = []
            for _, text, is_from_me, timestamp in rows:
                direction = "Me" if is_from_me else "Them"
                lines.append(f"[{timestamp}] {direction}: {truncate(text, MESSAGE_TEXT_LIMIT)}")
            content = "Recent Messages:\n" + "\n".join(lines)
            return [
                Episode(
                    id=None,
                    timestamp=time.time(),
                    source="messages",
                    content=content,
                    summary=f"{len(rows)} new messages ingested",
                    tags=["messages", "communication"],
                    importance=MESSAGES_IMPORTANCE,
                    metadata={"message_count": len(rows)},
                )
            ]
        except Exception as exc:
            log_exception(logger, "messages collect", exc)
            return []

    def _read_rows(self) -> list[tuple]:
        try:
            uri = f"file:{CHAT_DB}?mode=ro"
            with sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=2) as con:
                return con.execute(
                    """
                    SELECT m.ROWID, m.text, m.is_from_me,
                           datetime(m.date/1000000000 + strftime('%s','2001-01-01'), 'unixepoch', 'localtime')
                    FROM message m
                    WHERE m.ROWID > ? AND m.text IS NOT NULL AND length(m.text) > 3
                    ORDER BY m.ROWID ASC
                    LIMIT ?
                    """,
                    (self._last_rowid, MAX_MESSAGES),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.debug("messages database read: %s", exc)
            return []
