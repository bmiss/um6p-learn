"""SQLite storage for diagnostic attempts and guided practice sessions.

Stores only what assessment needs: a pseudonymous learner ID, the session,
question, response and correctness. Use synthetic IDs only until an
institutional privacy review approves storing real student data.
"""
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from core.config import DATABASE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    competency TEXT NOT NULL,
    response TEXT,
    correct INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_learner ON attempts(learner_id);
CREATE TABLE IF NOT EXISTS guided_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL,
    problem_id TEXT NOT NULL,
    competency TEXT NOT NULL,
    level INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    turns INTEGER NOT NULL,
    errors INTEGER NOT NULL,
    help_requests INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_guided_learner ON guided_sessions(learner_id);
"""


class ProgressStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or DATABASE_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex[:12]

    def record(self, learner_id, session_id, question, response, correct):
        if not learner_id:
            raise ValueError("learner_id is required")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO attempts (learner_id, session_id, question_id, "
                "competency, response, correct, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (learner_id, session_id, question["id"],
                 question["competency"],
                 None if response is None else str(response), int(correct),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def attempts(self, learner_id) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE learner_id = ? ORDER BY id",
                (learner_id,)).fetchall()
        return [{**dict(r), "correct": bool(r["correct"])} for r in rows]

    def record_guided(self, learner_id, problem, summary):
        """Store the outcome of a guided session (no message text)."""
        if not learner_id:
            raise ValueError("learner_id is required")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO guided_sessions (learner_id, problem_id, "
                "competency, level, outcome, turns, errors, help_requests, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (learner_id, problem["id"], problem["competency"],
                 int(problem["level"]), summary["outcome"], summary["turns"],
                 summary["errors"], summary["help_requests"],
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def guided_history(self, learner_id) -> list[dict]:
        """Guided sessions of a learner, most recent first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM guided_sessions WHERE learner_id = ? "
                "ORDER BY id DESC", (learner_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_learner(self, learner_id) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM attempts WHERE learner_id = ?",
                               (learner_id,))
            cur2 = conn.execute(
                "DELETE FROM guided_sessions WHERE learner_id = ?",
                (learner_id,))
            return cur.rowcount + cur2.rowcount
