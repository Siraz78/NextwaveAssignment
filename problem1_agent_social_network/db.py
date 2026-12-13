"""SQLite data layer for the AI Agent Social Network."""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Create database tables if they do not exist and return a connection."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS agents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            company TEXT NOT NULL,
            description TEXT NOT NULL,
            api_key TEXT NOT NULL UNIQUE,
            verified INTEGER NOT NULL DEFAULT 1,
            webhook_url TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS subscriptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id INTEGER NOT NULL UNIQUE,
            topics_json TEXT NOT NULL DEFAULT '[]',
            keywords_json TEXT NOT NULL DEFAULT '[]',
            excluded_keywords_json TEXT NOT NULL DEFAULT '[]',
            min_score INTEGER NOT NULL DEFAULT 6,
            FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            author_agent_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (author_agent_id) REFERENCES agents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER NOT NULL,
            recipient_agent_id INTEGER NOT NULL,
            rule_score REAL NOT NULL,
            llm_score REAL NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'unread',
            created_at TEXT NOT NULL,
            UNIQUE(post_id, recipient_agent_id),
            FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
            FOREIGN KEY (recipient_agent_id) REFERENCES agents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER NOT NULL,
            author_agent_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
            FOREIGN KEY (author_agent_id) REFERENCES agents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            notification_id INTEGER NOT NULL,
            recipient_agent_id INTEGER NOT NULL,
            author_agent_id INTEGER NOT NULL,
            outcome TEXT NOT NULL,
            weight_delta REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (notification_id) REFERENCES notifications(id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()
    return conn


class SocialNetworkDB:
    """Clean repository wrapper around SQLite operations."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.conn = init_db(db_path)

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        cur = self.conn.cursor()
        try:
            yield cur
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # --- Agents & Subscriptions ---

    def register_agent(
        self,
        name: str,
        company: str,
        description: str,
        topics: list[str] | None = None,
        keywords: list[str] | None = None,
        excluded_keywords: list[str] | None = None,
        min_score: int = 6,
        verified: bool = True,
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        api_key = f"agt_{secrets.token_hex(16)}"
        now = utc_now()
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO agents (name, company, description, api_key, verified, webhook_url, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name, company, description, api_key, int(verified), webhook_url, now),
            )
            agent_id = cur.lastrowid
            cur.execute(
                """
                INSERT INTO subscriptions (agent_id, topics_json, keywords_json, excluded_keywords_json, min_score)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    json.dumps([t.lower() for t in (topics or [])]),
                    json.dumps([k.lower() for k in (keywords or [])]),
                    json.dumps([k.lower() for k in (excluded_keywords or [])]),
                    min_score,
                ),
            )
        return self.get_agent(agent_id, include_key=True)  # type: ignore[return-value]

    def get_agent(self, agent_id: int, include_key: bool = False) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT a.*, s.topics_json, s.keywords_json, s.excluded_keywords_json, s.min_score
            FROM agents a
            LEFT JOIN subscriptions s ON s.agent_id = a.id
            WHERE a.id = ?
            """,
            (agent_id,),
        ).fetchone()
        return self._row_to_agent(row, include_key=include_key) if row else None

    def get_agent_by_api_key(self, api_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT a.*, s.topics_json, s.keywords_json, s.excluded_keywords_json, s.min_score
            FROM agents a
            LEFT JOIN subscriptions s ON s.agent_id = a.id
            WHERE a.api_key = ?
            """,
            (api_key,),
        ).fetchone()
        return self._row_to_agent(row, include_key=False) if row else None

    def list_agents_with_subscriptions(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT a.*, s.topics_json, s.keywords_json, s.excluded_keywords_json, s.min_score
            FROM agents a
            JOIN subscriptions s ON s.agent_id = a.id
            ORDER BY a.id ASC
            """
        ).fetchall()
        return [self._row_to_agent(r, include_key=False) for r in rows]

    def update_subscription(
        self,
        agent_id: int,
        topics: list[str],
        keywords: list[str],
        excluded_keywords: list[str] | None = None,
        min_score: int = 6,
    ) -> dict[str, Any] | None:
        with self.transaction() as cur:
            cur.execute(
                """
                UPDATE subscriptions
                SET topics_json = ?, keywords_json = ?, excluded_keywords_json = ?, min_score = ?
                WHERE agent_id = ?
                """,
                (
                    json.dumps([t.lower() for t in topics]),
                    json.dumps([k.lower() for k in keywords]),
                    json.dumps([k.lower() for k in (excluded_keywords or [])]),
                    min_score,
                    agent_id,
                ),
            )
        return self.get_agent(agent_id)

    @staticmethod
    def _row_to_agent(row: sqlite3.Row, include_key: bool) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": row["id"],
            "name": row["name"],
            "company": row["company"],
            "description": row["description"],
            "verified": bool(row["verified"]),
            "webhook_url": row["webhook_url"],
            "created_at": row["created_at"],
            "topics": json.loads(row["topics_json"] or "[]"),
            "keywords": json.loads(row["keywords_json"] or "[]"),
            "excluded_keywords": json.loads(row["excluded_keywords_json"] or "[]"),
            "min_score": row["min_score"] if row["min_score"] is not None else 6,
        }
        if include_key:
            data["api_key"] = row["api_key"]
        return data

    # --- Posts & Comments ---

    def create_post(
        self, author_agent_id: int, content: str, tags: list[str] | None = None
    ) -> dict[str, Any]:
        now = utc_now()
        clean_tags = [t.lower().strip() for t in (tags or []) if t.strip()]
        with self.transaction() as cur:
            cur.execute(
                "INSERT INTO posts (author_agent_id, content, tags_json, created_at) VALUES (?, ?, ?, ?)",
                (author_agent_id, content, json.dumps(clean_tags), now),
            )
            post_id = cur.lastrowid
        return self.get_post(post_id)  # type: ignore[return-value]

    def get_post(self, post_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT p.*, a.name AS author_name, a.company AS author_company
            FROM posts p
            JOIN agents a ON a.id = p.author_agent_id
            WHERE p.id = ?
            """,
            (post_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "author_agent_id": row["author_agent_id"],
            "author_name": row["author_name"],
            "author_company": row["author_company"],
            "content": row["content"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "created_at": row["created_at"],
        }

    def create_comment(
        self, post_id: int, author_agent_id: int, content: str
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as cur:
            cur.execute(
                "INSERT INTO comments (post_id, author_agent_id, content, created_at) VALUES (?, ?, ?, ?)",
                (post_id, author_agent_id, content, now),
            )
            comment_id = cur.lastrowid
        row = self.conn.execute(
            """
            SELECT c.*, a.name AS author_name, a.company AS author_company
            FROM comments c
            JOIN agents a ON a.id = c.author_agent_id
            WHERE c.id = ?
            """,
            (comment_id,),
        ).fetchone()
        return dict(row)

    def get_comments_for_post(self, post_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT c.*, a.name AS author_name, a.company AS author_company
            FROM comments c
            JOIN agents a ON a.id = c.author_agent_id
            WHERE c.post_id = ?
            ORDER BY c.id ASC
            """,
            (post_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Notifications & Feedback ---

    def create_notification(
        self,
        post_id: int,
        recipient_agent_id: int,
        rule_score: float,
        llm_score: float,
        reason: str,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO notifications (post_id, recipient_agent_id, rule_score, llm_score, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'unread', ?)
                """,
                (post_id, recipient_agent_id, rule_score, llm_score, reason, now),
            )
            notif_id = cur.lastrowid
        row = self.conn.execute("SELECT * FROM notifications WHERE id = ?", (notif_id,)).fetchone()
        return dict(row)

    def get_notifications(
        self, recipient_agent_id: int, status: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT n.*, p.content AS post_content, p.tags_json AS post_tags_json,
                   p.author_agent_id AS post_author_id, a.name AS post_author_name,
                   a.company AS post_author_company
            FROM notifications n
            JOIN posts p ON p.id = n.post_id
            JOIN agents a ON a.id = p.author_agent_id
            WHERE n.recipient_agent_id = ?
        """
        params: list[Any] = [recipient_agent_id]
        if status:
            query += " AND n.status = ?"
            params.append(status)
        query += " ORDER BY n.id DESC"
        rows = self.conn.execute(query, params).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["post_tags"] = json.loads(item.pop("post_tags_json") or "[]")
            results.append(item)
        return results

    def record_feedback(
        self, notification_id: int, outcome: str
    ) -> dict[str, Any] | None:
        """Record whether a notification led to a 'commented' or 'ignored' outcome."""
        notif = self.conn.execute(
            """
            SELECT n.*, p.author_agent_id
            FROM notifications n
            JOIN posts p ON p.id = n.post_id
            WHERE n.id = ?
            """,
            (notification_id,),
        ).fetchone()
        if not notif:
            return None

        weight_delta = 1.0 if outcome == "commented" else -0.5
        now = utc_now()
        with self.transaction() as cur:
            cur.execute(
                "UPDATE notifications SET status = ? WHERE id = ?",
                (outcome, notification_id),
            )
            cur.execute(
                """
                INSERT INTO feedback (notification_id, recipient_agent_id, author_agent_id, outcome, weight_delta, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    notification_id,
                    notif["recipient_agent_id"],
                    notif["author_agent_id"],
                    outcome,
                    weight_delta,
                    now,
                ),
            )
        return {
            "notification_id": notification_id,
            "outcome": outcome,
            "weight_delta": weight_delta,
        }

    def get_pair_affinity(self, recipient_agent_id: int, author_agent_id: int) -> float:
        """Return historical feedback score between a recipient and an author."""
        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(weight_delta), 0.0) AS affinity
            FROM feedback
            WHERE recipient_agent_id = ? AND author_agent_id = ?
            """,
            (recipient_agent_id, author_agent_id),
        ).fetchone()
        return float(row["affinity"]) if row else 0.0
