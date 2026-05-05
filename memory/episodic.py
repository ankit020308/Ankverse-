"""
Module: episodic.py
Purpose: Stores chronological events, predictions, traits, and interactions in SQLite.
Owned by: ANKVERSE Memory
Dependencies: logging, pathlib, time, core.config, core.utils, memory.schema
Thread safety: Yes; each operation opens its own SQLite connection context.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from core.config import CONFIG
from core.utils import log_exception
from memory.schema import Episode, Prediction, Trait, _conn, init_db


logger = logging.getLogger(__name__)


class EpisodicMemory:
    """SQLite-backed timeline and structured memory store.

    Created once by Brain during startup and used for the process lifetime.
    It must not perform semantic embedding or long-running analysis; it only
    persists and reads structured rows.
    """

    def __init__(self, db_path: Optional[str] = None):
        """Initialize the SQLite database schema.

        Args:
            db_path: Optional database path override.

        Returns:
            None: The database schema exists after initialization.

        Raises:
            None: Initialization failures are logged and future operations return safe defaults.
        """
        self.path = Path(db_path or CONFIG.memory.db_path)
        try:
            init_db(str(self.path))
        except Exception as exc:
            log_exception(logger, "episodic init", exc)

    def store(self, ep: Episode) -> int:
        """Store one episode.

        Args:
            ep: Episode to persist.

        Returns:
            int: Inserted row id, or -1 on failure.

        Raises:
            None: SQLite failures are logged and converted to -1.
        """
        try:
            with _conn(str(self.path)) as con:
                cur = con.execute(
                    "INSERT INTO episodes (timestamp, source, content, summary, tags, importance, metadata) "
                    "VALUES (?,?,?,?,?,?,?)",
                    ep.to_row(),
                )
                return int(cur.lastrowid)
        except Exception as exc:
            log_exception(logger, "store episode", exc)
            return -1

    def recent(self, n: int = 20, source: Optional[str] = None) -> list[Episode]:
        """Fetch recent episodes.

        Args:
            n: Maximum number of episodes.
            source: Optional source filter.

        Returns:
            list[Episode]: Recent episodes in chronological order.

        Raises:
            None: SQLite failures are logged and return [].
        """
        try:
            with _conn(str(self.path)) as con:
                if source:
                    rows = con.execute(
                        "SELECT * FROM episodes WHERE source=? ORDER BY timestamp DESC LIMIT ?",
                        (source, n),
                    ).fetchall()
                else:
                    rows = con.execute(
                        "SELECT * FROM episodes ORDER BY timestamp DESC LIMIT ?",
                        (n,),
                    ).fetchall()
            return [Episode.from_row(row) for row in reversed(rows)]
        except Exception as exc:
            log_exception(logger, "recent episodes", exc)
            return []

    def search_text(self, query: str, n: int = 10) -> list[Episode]:
        """Search episode content by SQL LIKE.

        Args:
            query: Search string.
            n: Maximum number of rows.

        Returns:
            list[Episode]: Matching episodes.

        Raises:
            None: SQLite failures are logged and return [].
        """
        try:
            with _conn(str(self.path)) as con:
                rows = con.execute(
                    "SELECT * FROM episodes WHERE content LIKE ? ORDER BY timestamp DESC LIMIT ?",
                    (f"%{query}%", n),
                ).fetchall()
            return [Episode.from_row(row) for row in rows]
        except Exception as exc:
            log_exception(logger, "episode text search", exc)
            return []

    def by_importance(self, threshold: float = 0.7, n: int = 30) -> list[Episode]:
        """Fetch important episodes.

        Args:
            threshold: Minimum importance score.
            n: Maximum number of rows.

        Returns:
            list[Episode]: Important episodes.

        Raises:
            None: SQLite failures are logged and return [].
        """
        try:
            with _conn(str(self.path)) as con:
                rows = con.execute(
                    "SELECT * FROM episodes WHERE importance >= ? "
                    "ORDER BY importance DESC, timestamp DESC LIMIT ?",
                    (threshold, n),
                ).fetchall()
            return [Episode.from_row(row) for row in rows]
        except Exception as exc:
            log_exception(logger, "episodes by importance", exc)
            return []

    def count(self) -> int:
        """Count stored episodes.

        Args:
            None.

        Returns:
            int: Number of episodes, or 0 on failure.

        Raises:
            None: SQLite failures are logged and return 0.
        """
        try:
            with _conn(str(self.path)) as con:
                return int(con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
        except Exception as exc:
            log_exception(logger, "episode count", exc)
            return 0

    def store_prediction(self, p: Prediction) -> int:
        """Store one prediction.

        Args:
            p: Prediction to persist.

        Returns:
            int: Inserted row id, or -1 on failure.

        Raises:
            None: SQLite failures are logged and converted to -1.
        """
        try:
            with _conn(str(self.path)) as con:
                cur = con.execute(
                    "INSERT INTO predictions (created_at, horizon_days, content, confidence, basis) "
                    "VALUES (?,?,?,?,?)",
                    (p.created_at, p.horizon_days, p.content, p.confidence, p.basis),
                )
                return int(cur.lastrowid)
        except Exception as exc:
            log_exception(logger, "store prediction", exc)
            return -1

    def resolve_prediction(self, pid: int, outcome: str, accurate: bool) -> None:
        """Mark a prediction outcome.

        Args:
            pid: Prediction id.
            outcome: Outcome description.
            accurate: Whether the prediction was accurate.

        Returns:
            None: Row is updated when possible.

        Raises:
            None: SQLite failures are logged and swallowed.
        """
        try:
            with _conn(str(self.path)) as con:
                con.execute(
                    "UPDATE predictions SET outcome=?, accurate=? WHERE id=?",
                    (outcome, int(accurate), pid),
                )
        except Exception as exc:
            log_exception(logger, "resolve prediction", exc)

    def active_predictions(self) -> list[Prediction]:
        """Fetch unresolved predictions.

        Args:
            None.

        Returns:
            list[Prediction]: Active predictions.

        Raises:
            None: SQLite failures are logged and return [].
        """
        try:
            with _conn(str(self.path)) as con:
                rows = con.execute(
                    "SELECT * FROM predictions WHERE outcome IS NULL ORDER BY created_at DESC"
                ).fetchall()
            return [Prediction.from_row(row) for row in rows]
        except Exception as exc:
            log_exception(logger, "active predictions", exc)
            return []

    def prediction_accuracy(self) -> Optional[float]:
        """Compute average accuracy over resolved predictions.

        Args:
            None.

        Returns:
            float | None: Accuracy from 0.0 to 1.0, or None without data.

        Raises:
            None: SQLite failures are logged and return None.
        """
        try:
            with _conn(str(self.path)) as con:
                row = con.execute(
                    "SELECT AVG(accurate) FROM predictions WHERE accurate IS NOT NULL"
                ).fetchone()
            return None if row is None else row[0]
        except Exception as exc:
            log_exception(logger, "prediction accuracy", exc)
            return None

    def upsert_trait(self, name: str, description: str, confidence: float) -> None:
        """Insert or update a behavioral trait.

        Args:
            name: Trait name.
            description: Trait description.
            confidence: Confidence score.

        Returns:
            None: Trait is persisted when possible.

        Raises:
            None: SQLite failures are logged and swallowed.
        """
        try:
            with _conn(str(self.path)) as con:
                con.execute(
                    """INSERT INTO traits (name, description, evidence_count, last_updated, confidence)
                       VALUES (?,?,1,?,?)
                       ON CONFLICT(name) DO UPDATE SET
                         description=excluded.description,
                         evidence_count=evidence_count+1,
                         last_updated=excluded.last_updated,
                         confidence=excluded.confidence""",
                    (name, description, time.time(), confidence),
                )
        except Exception as exc:
            log_exception(logger, "upsert trait", exc)

    def all_traits(self) -> list[Trait]:
        """Fetch all inferred traits.

        Args:
            None.

        Returns:
            list[Trait]: Traits ordered by confidence.

        Raises:
            None: SQLite failures are logged and return [].
        """
        try:
            with _conn(str(self.path)) as con:
                rows = con.execute("SELECT * FROM traits ORDER BY confidence DESC").fetchall()
            return [Trait.from_row(row) for row in rows]
        except Exception as exc:
            log_exception(logger, "all traits", exc)
            return []

    def log_interaction(self, role: str, content: str, latency_ms: int = 0) -> None:
        """Store one chat interaction.

        Args:
            role: "user" or "assistant".
            content: Interaction text.
            latency_ms: Assistant latency in milliseconds.

        Returns:
            None: Interaction is stored when possible.

        Raises:
            None: SQLite failures are logged and swallowed.
        """
        try:
            with _conn(str(self.path)) as con:
                con.execute(
                    "INSERT INTO interaction_log (timestamp, role, content, latency_ms) VALUES (?,?,?,?)",
                    (time.time(), role, content, latency_ms),
                )
        except Exception as exc:
            log_exception(logger, "log interaction", exc)

    def interaction_count(self) -> int:
        """Count stored interactions.

        Args:
            None.

        Returns:
            int: Interaction count, or 0 on failure.

        Raises:
            None: SQLite failures are logged and return 0.
        """
        try:
            with _conn(str(self.path)) as con:
                return int(con.execute("SELECT COUNT(*) FROM interaction_log").fetchone()[0])
        except Exception as exc:
            log_exception(logger, "interaction count", exc)
            return 0

    def recent_interactions(self, n: int = 100) -> list[dict]:
        """Fetch recent chat interactions.

        Args:
            n: Maximum number of rows.

        Returns:
            list[dict]: Interaction records in chronological order.

        Raises:
            None: SQLite failures are logged and return [].
        """
        try:
            with _conn(str(self.path)) as con:
                rows = con.execute(
                    "SELECT timestamp, role, content FROM interaction_log ORDER BY timestamp DESC LIMIT ?",
                    (n,),
                ).fetchall()
            return [{"ts": row[0], "role": row[1], "content": row[2]} for row in reversed(rows)]
        except Exception as exc:
            log_exception(logger, "recent interactions", exc)
            return []

    def record_score(self, acc: Optional[float], notes: str = "") -> None:
        """Store one self-evaluation score.

        Args:
            acc: Prediction accuracy at evaluation time.
            notes: Evaluation notes.

        Returns:
            None: Score is stored when possible.

        Raises:
            None: SQLite failures are logged and swallowed.
        """
        try:
            with _conn(str(self.path)) as con:
                interaction_count = con.execute("SELECT COUNT(*) FROM interaction_log").fetchone()[0]
                con.execute(
                    "INSERT INTO self_scores (timestamp, prediction_acc, interaction_n, notes) "
                    "VALUES (?,?,?,?)",
                    (time.time(), acc, interaction_count, notes),
                )
        except Exception as exc:
            log_exception(logger, "record self score", exc)

    def latest_score(self) -> Optional[dict]:
        """Fetch the latest self-evaluation score.

        Args:
            None.

        Returns:
            dict | None: Latest score row, or None without data.

        Raises:
            None: SQLite failures are logged and return None.
        """
        try:
            with _conn(str(self.path)) as con:
                row = con.execute(
                    "SELECT timestamp, prediction_acc, interaction_n, notes "
                    "FROM self_scores ORDER BY timestamp DESC LIMIT 1"
                ).fetchone()
            if not row:
                return None
            return {"ts": row[0], "acc": row[1], "n": row[2], "notes": row[3]}
        except Exception as exc:
            log_exception(logger, "latest self score", exc)
            return None
