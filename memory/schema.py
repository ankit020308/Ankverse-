"""
SQLite schema + lightweight ORM for episodic and structured memory.
"""
import sqlite3
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from typing import Optional, Any
from core.config import CONFIG


@dataclass
class Episode:
    """A single observed event or interaction."""
    id: Optional[int]
    timestamp: float
    source: str          # "user", "screen", "audio", "calendar", "messages", "system"
    content: str
    summary: Optional[str]
    tags: list[str]
    importance: float    # 0.0 – 1.0, set by brain
    metadata: dict[str, Any]

    def to_row(self) -> tuple:
        return (
            self.timestamp, self.source, self.content,
            self.summary, json.dumps(self.tags),
            self.importance, json.dumps(self.metadata),
        )

    @staticmethod
    def from_row(row) -> "Episode":
        return Episode(
            id=row[0], timestamp=row[1], source=row[2],
            content=row[3], summary=row[4],
            tags=json.loads(row[5] or "[]"),
            importance=row[6],
            metadata=json.loads(row[7] or "{}"),
        )


@dataclass
class Prediction:
    id: Optional[int]
    created_at: float
    horizon_days: int
    content: str          # the prediction text
    confidence: float     # 0.0 – 1.0
    outcome: Optional[str]  # recorded later
    accurate: Optional[bool]
    basis: str            # which memories/observations led to this

    @staticmethod
    def from_row(row) -> "Prediction":
        return Prediction(
            id=row[0], created_at=row[1], horizon_days=row[2],
            content=row[3], confidence=row[4],
            outcome=row[5], accurate=None if row[6] is None else bool(row[6]),
            basis=row[7] or "",
        )


@dataclass
class Trait:
    """A stable behavioral trait or preference inferred from observations."""
    id: Optional[int]
    name: str
    description: str
    evidence_count: int
    last_updated: float
    confidence: float

    @staticmethod
    def from_row(row) -> "Trait":
        return Trait(
            id=row[0], name=row[1], description=row[2],
            evidence_count=row[3], last_updated=row[4], confidence=row[5],
        )


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   REAL    NOT NULL,
    source      TEXT    NOT NULL,
    content     TEXT    NOT NULL,
    summary     TEXT,
    tags        TEXT    DEFAULT '[]',
    importance  REAL    DEFAULT 0.5,
    metadata    TEXT    DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(timestamp);
CREATE INDEX IF NOT EXISTS idx_episodes_source ON episodes(source);

CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  REAL    NOT NULL,
    horizon_days INTEGER NOT NULL,
    content     TEXT    NOT NULL,
    confidence  REAL    NOT NULL,
    outcome     TEXT,
    accurate    INTEGER,        -- 0/1/NULL
    basis       TEXT    DEFAULT ''
);

CREATE TABLE IF NOT EXISTS traits (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT UNIQUE NOT NULL,
    description    TEXT NOT NULL,
    evidence_count INTEGER DEFAULT 1,
    last_updated   REAL NOT NULL,
    confidence     REAL DEFAULT 0.5
);

CREATE TABLE IF NOT EXISTS self_scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       REAL NOT NULL,
    prediction_acc  REAL,   -- rolling accuracy
    interaction_n   INTEGER,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS interaction_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   REAL    NOT NULL,
    role        TEXT    NOT NULL,  -- "user" | "assistant"
    content     TEXT    NOT NULL,
    latency_ms  INTEGER
);
"""


@contextmanager
def _conn(path: str):
    con = sqlite3.connect(path, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db(path: str):
    with _conn(path) as con:
        con.executescript(SCHEMA_SQL)


def get_conn(path: Optional[str] = None):
    """Return a persistent connection (caller manages lifecycle)."""
    p = path or CONFIG.memory.db_path
    con = sqlite3.connect(p, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    return con
