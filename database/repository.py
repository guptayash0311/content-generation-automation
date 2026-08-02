"""
Repository — Data access layer for the SQLite database.

All database interactions are centralised here. No raw SQL appears outside
this module. Uses a context-manager pattern for connection lifecycle.

Design decisions:
- Each public method opens and closes its own connection (simplicity over pooling).
- WAL mode enabled for better concurrent read performance.
- Foreign keys enforced via PRAGMA.
- Upsert semantics via INSERT OR REPLACE / ON CONFLICT DO UPDATE.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class Repository:
    """
    SQLite repository providing all CRUD operations for the platform.

    Instantiate once per pipeline run and pass to MemoryAgent via DI.
    The db_path parent directory is created automatically if it does not exist.

    Args:
        db_path: Path to the SQLite database file (e.g. 'data/content_radar.db').
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Yield a configured database connection.

        Settings applied:
        - row_factory = sqlite3.Row  (dict-like access to columns)
        - journal_mode = WAL         (write-ahead logging, better concurrency)
        - foreign_keys = ON          (referential integrity)

        The context manager commits on clean exit and rolls back on exception.
        """
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialise_schema(self) -> None:
        """Apply the DDL schema file on first connection. Idempotent."""
        schema_path = Path(__file__).parent / "schema.sql"
        schema_sql = schema_path.read_text(encoding="utf-8")
        with self._get_connection() as conn:
            conn.executescript(schema_sql)
        logger.debug("Database schema initialised at '%s'", self._db_path)

    # ------------------------------------------------------------------
    # Topic read operations
    # ------------------------------------------------------------------

    def topic_exists(self, topic_id: str) -> bool:
        """Return True if a topic with this ID already exists in the database."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM topics WHERE id = ?", (topic_id,)
            ).fetchone()
        return row is not None

    def is_topic_emailed(self, topic_id: str) -> bool:
        """Return True if the topic has already been marked as emailed."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT email_sent FROM topics WHERE id = ?", (topic_id,)
            ).fetchone()
        return bool(row["email_sent"]) if row else False

    def get_recently_emailed_topic_ids(self, days: int = 14) -> list[str]:
        """
        Return IDs of topics that were emailed within the last `days` days.

        Used by MemoryAgent to enforce the cooldown window.

        Args:
            days: Cooldown period in days.

        Returns:
            List of topic ID strings.
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id FROM topics
                WHERE email_sent = 1
                  AND created_at >= datetime('now', ?)
                """,
                (f"-{days} days",),
            ).fetchall()
        return [row["id"] for row in rows]

    # ------------------------------------------------------------------
    # Topic write operations
    # ------------------------------------------------------------------

    def upsert_topic(
        self,
        *,
        topic_id: str,
        title: str,
        summary: str,
        primary_source: str,
        primary_url: str,
        published_date: Optional[str],
        workflow: str,
        weighted_score: float,
        content_type: str,
    ) -> None:
        """
        Insert a topic if it doesn't exist; update score/type if it does.

        Args:
            topic_id: UUID topic identifier.
            title: Topic title.
            summary: Synthesised summary.
            primary_source: Source identifier of the primary contributing item.
            primary_url: URL of the primary contributing item.
            published_date: ISO 8601 date string or None.
            workflow: 'weekly' or 'priority'.
            weighted_score: Final computed score.
            content_type: Content archetype string.
        """
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO topics (
                    id, title, summary, primary_source, primary_url,
                    published_date, workflow, weighted_score, content_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    weighted_score = excluded.weighted_score,
                    content_type   = excluded.content_type,
                    workflow       = excluded.workflow
                """,
                (
                    topic_id, title, summary, primary_source, primary_url,
                    published_date, workflow, weighted_score, content_type,
                ),
            )
        logger.debug("Upserted topic '%s' (id=%s)", title[:60], topic_id[:8])

    def upsert_topic_scores(self, topic_id: str, scores: dict[str, float]) -> None:
        """
        Insert or replace the dimensional scores for a topic.

        Args:
            topic_id: Topic identifier (must already exist in topics table).
            scores: Dict mapping dimension names to float scores (0–10).
        """
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO topic_scores (
                    topic_id, virality_score, novelty_score, engineering_impact,
                    business_impact, educational_value, visual_demo_potential,
                    instagram_suitability, community_interest, industry_impact
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    topic_id,
                    scores.get("virality_score", 0.0),
                    scores.get("novelty_score", 0.0),
                    scores.get("engineering_impact", 0.0),
                    scores.get("business_impact", 0.0),
                    scores.get("educational_value", 0.0),
                    scores.get("visual_demo_potential", 0.0),
                    scores.get("instagram_suitability", 0.0),
                    scores.get("community_interest", 0.0),
                    scores.get("industry_impact", 0.0),
                ),
            )

    def mark_topics_emailed(self, topic_ids: list[str]) -> None:
        """
        Set email_sent = 1 and brief_generated = 1 for the given topic IDs.

        Args:
            topic_ids: List of topic IDs to mark.
        """
        if not topic_ids:
            return
        placeholders = ",".join("?" * len(topic_ids))
        with self._get_connection() as conn:
            conn.execute(
                f"UPDATE topics "
                f"SET email_sent = 1, brief_generated = 1 "
                f"WHERE id IN ({placeholders})",
                topic_ids,
            )
        logger.info("Marked %d topic(s) as emailed.", len(topic_ids))

    # ------------------------------------------------------------------
    # Email log operations
    # ------------------------------------------------------------------

    def log_email(
        self,
        *,
        workflow: str,
        topic_ids: list[str],
        subject: str,
        recipient: str,
        status: str = "sent",
    ) -> None:
        """
        Record an email send event in the audit log.

        Args:
            workflow: 'weekly' or 'priority'.
            topic_ids: List of topic IDs included in this email.
            subject: Email subject line.
            recipient: Recipient email address.
            status: 'sent' | 'failed' | 'dry_run'.
        """
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO email_log (workflow, topic_ids, subject, recipient, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (workflow, json.dumps(topic_ids), subject, recipient, status),
            )
        logger.info(
            "Email log: workflow=%s, topics=%d, status=%s", workflow, len(topic_ids), status
        )
