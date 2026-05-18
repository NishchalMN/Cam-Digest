"""
SQLite event store.

Why SQLite:
  - Zero config, no server process — perfect for edge/home deployment
  - Single file (events.db) — easy to backup, move, inspect
  - WAL mode enables concurrent reads (dashboard) while pipeline writes
  - Handles thousands of events/day without breaking a sweat

WAL (Write-Ahead Logging) mode:
  Default SQLite uses rollback journal — writers block readers.
  WAL lets readers see a consistent snapshot while writers append to a log.
  Critical for us: the web dashboard reads events while the inference pipeline writes.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from ni.events.models import Event

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 3

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id       TEXT NOT NULL,
    track_id        INTEGER NOT NULL,
    class_name      TEXT NOT NULL,
    confidence      REAL NOT NULL,
    bbox_json       TEXT DEFAULT '[]',
    thumbnail_path  TEXT,
    clip_path       TEXT,
    evidence_json   TEXT DEFAULT '{}',
    behavior_json   TEXT DEFAULT '{}',
    quality_json    TEXT DEFAULT '{}',
    entered_at      TIMESTAMP NOT NULL,
    exited_at       TIMESTAMP,
    duration_sec    REAL DEFAULT 0.0,
    action_label    TEXT,
    action_confidence REAL,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_CREATE_INDICES = """
CREATE INDEX IF NOT EXISTS idx_events_camera_time ON events(camera_id, entered_at);
CREATE INDEX IF NOT EXISTS idx_events_class ON events(class_name);
CREATE INDEX IF NOT EXISTS idx_events_entered ON events(entered_at);
"""

_CREATE_VERSION = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
"""


class EventStore:
    """
    Persistent event storage backed by SQLite.

    Thread safety: each method acquires its own connection.
    SQLite in WAL mode supports one writer + many readers concurrently.
    """

    def __init__(self, db_path: str = "data/events.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create tables and enable WAL mode."""
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")  # wait up to 5s if locked
            conn.executescript(_CREATE_TABLE)
            self._ensure_columns(conn)
            conn.executescript(_CREATE_INDICES)
            conn.executescript(_CREATE_VERSION)

            # Track schema version
            cur = conn.execute("SELECT version FROM schema_version")
            row = cur.fetchone()
            if row is None:
                conn.execute("INSERT INTO schema_version VALUES (?)", (_SCHEMA_VERSION,))
            elif row["version"] < _SCHEMA_VERSION:
                conn.execute("UPDATE schema_version SET version = ?", (_SCHEMA_VERSION,))
            conn.commit()

        logger.info(f"Event store initialized: {self.db_path}")

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection) -> None:
        """Add new columns to existing SQLite databases without destructive migration."""
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
        if "evidence_json" not in existing:
            conn.execute("ALTER TABLE events ADD COLUMN evidence_json TEXT DEFAULT '{}'")
        if "behavior_json" not in existing:
            conn.execute("ALTER TABLE events ADD COLUMN behavior_json TEXT DEFAULT '{}'")
        if "quality_json" not in existing:
            conn.execute("ALTER TABLE events ADD COLUMN quality_json TEXT DEFAULT '{}'")

    @contextmanager
    def _connect(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(
            str(self.db_path),
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def insert(self, event: Event) -> int:
        """Insert an event and return its ID."""
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO events
                   (camera_id, track_id, class_name, confidence, bbox_json,
                    thumbnail_path, clip_path, evidence_json, behavior_json, quality_json,
                    entered_at, exited_at, duration_sec,
                    action_label, action_confidence)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.camera_id,
                    event.track_id,
                    event.class_name,
                    event.confidence,
                    event.bbox_json,
                    event.thumbnail_path,
                    event.clip_path,
                    event.evidence_json,
                    event.behavior_json,
                    event.quality_json,
                    event.entered_at,
                    event.exited_at,
                    event.duration_sec,
                    event.action_label,
                    event.action_confidence,
                ),
            )
            conn.commit()
            return cur.lastrowid

    def get_events(
        self,
        camera_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        class_name: str | None = None,
        limit: int = 100,
    ) -> list[Event]:
        """Query events with optional filters."""
        query = "SELECT * FROM events WHERE 1=1"
        params: list = []

        if camera_id:
            query += " AND camera_id = ?"
            params.append(camera_id)
        if start:
            query += " AND entered_at >= ?"
            params.append(start)
        if end:
            query += " AND entered_at <= ?"
            params.append(end)
        if class_name:
            query += " AND class_name = ?"
            params.append(class_name)

        query += " ORDER BY entered_at DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_event(r) for r in rows]

    def get_event_counts(
        self,
        camera_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> dict[str, int]:
        """Get event counts grouped by class_name."""
        query = "SELECT class_name, COUNT(*) as cnt FROM events WHERE 1=1"
        params: list = []

        if camera_id:
            query += " AND camera_id = ?"
            params.append(camera_id)
        if start:
            query += " AND entered_at >= ?"
            params.append(start)
        if end:
            query += " AND entered_at <= ?"
            params.append(end)

        query += " GROUP BY class_name"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return {r["class_name"]: r["cnt"] for r in rows}

    def get_recent(self, limit: int = 20) -> list[Event]:
        """Get the most recent events."""
        return self.get_events(limit=limit)

    def count(self) -> int:
        """Total event count."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
            return row[0]

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        """Convert a sqlite3.Row to an Event model."""
        return Event(
            id=row["id"],
            camera_id=row["camera_id"],
            track_id=row["track_id"],
            class_name=row["class_name"],
            confidence=row["confidence"],
            bbox_json=row["bbox_json"],
            thumbnail_path=row["thumbnail_path"],
            clip_path=row["clip_path"],
            evidence_json=row["evidence_json"],
            behavior_json=row["behavior_json"],
            quality_json=row["quality_json"],
            entered_at=row["entered_at"],
            exited_at=row["exited_at"],
            duration_sec=row["duration_sec"],
            action_label=row["action_label"],
            action_confidence=row["action_confidence"],
            created_at=row["created_at"],
        )
