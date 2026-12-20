"""
Module `slapcrt.core.persistence.sqlite_repo` — relational SQLite index over the event log.

Why do we combine JSONL + SQLite (a pattern from DeepSeek Harness)?
- A JSONL file is great for full auditing and replaying the event stream,
- SQLite lets us instantly query aggregated data (e.g. "how many dollars did we spend today across
  all sessions?" for the `daily_cap_usd` limit in `BudgetGuard`, or what a session's last
  `checkpoint_sha` was).

In Python we use the built-in `sqlite3` module from the standard library — no native extensions to compile!
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..events import SessionState


@dataclass(slots=True)
class SessionRecord:
    id: str
    title: str
    cwd: str
    state: SessionState
    created_at: int
    checkpoint_sha: str | None


@dataclass(slots=True)
class TurnRecord:
    session_id: str
    seq: int
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    created_at: int


@dataclass(slots=True)
class EscalationRecord:
    session_id: str
    turn: int
    level: int
    from_model: str
    to_model: str
    trigger: str
    created_at: int


@dataclass(slots=True)
class CheckpointRecord:
    session_id: str
    git_sha: str
    created_at: int


class SqliteSessionRepository:
    """SQLite repository holding the `sessions`, `turns`, `escalations` and `checkpoints` tables."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        if str(db_path) != ":memory:":
            p = Path(db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(p))
        else:
            self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
              id TEXT PRIMARY KEY,
              title TEXT NOT NULL,
              cwd TEXT NOT NULL,
              state TEXT NOT NULL,
              created_at INTEGER NOT NULL,
              checkpoint_sha TEXT
            );

            CREATE TABLE IF NOT EXISTS turns (
              session_id TEXT NOT NULL,
              seq INTEGER NOT NULL,
              model TEXT NOT NULL,
              tokens_in INTEGER NOT NULL,
              tokens_out INTEGER NOT NULL,
              cost_usd REAL NOT NULL,
              created_at INTEGER NOT NULL,
              PRIMARY KEY (session_id, seq)
            );

            CREATE TABLE IF NOT EXISTS escalations (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id TEXT NOT NULL,
              turn INTEGER NOT NULL,
              level INTEGER NOT NULL,
              from_model TEXT NOT NULL,
              to_model TEXT NOT NULL,
              trigger TEXT NOT NULL,
              created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id TEXT NOT NULL,
              git_sha TEXT NOT NULL,
              created_at INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    def save_session(self, record: SessionRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO sessions (id, title, cwd, state, created_at, checkpoint_sha)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              title = excluded.title,
              cwd = excluded.cwd,
              state = excluded.state,
              checkpoint_sha = excluded.checkpoint_sha
            """,
            (
                record.id,
                record.title,
                record.cwd,
                record.state,
                record.created_at,
                record.checkpoint_sha,
            ),
        )
        self._conn.commit()

    def get_session(self, session_id: str) -> SessionRecord | None:
        row = self._conn.execute(
            "SELECT id, title, cwd, state, created_at, checkpoint_sha FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return SessionRecord(
            id=row["id"],
            title=row["title"],
            cwd=row["cwd"],
            state=row["state"],
            created_at=int(row["created_at"]),
            checkpoint_sha=row["checkpoint_sha"],
        )

    def list_sessions(self) -> list[SessionRecord]:
        rows = self._conn.execute(
            "SELECT id, title, cwd, state, created_at, checkpoint_sha FROM sessions ORDER BY created_at DESC"
        ).fetchall()
        return [
            SessionRecord(
                id=r["id"],
                title=r["title"],
                cwd=r["cwd"],
                state=r["state"],
                created_at=int(r["created_at"]),
                checkpoint_sha=r["checkpoint_sha"],
            )
            for r in rows
        ]

    def record_turn(self, turn: TurnRecord) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO turns
            (session_id, seq, model, tokens_in, tokens_out, cost_usd, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn.session_id,
                turn.seq,
                turn.model,
                turn.tokens_in,
                turn.tokens_out,
                turn.cost_usd,
                turn.created_at,
            ),
        )
        self._conn.commit()

    def get_turns(self, session_id: str) -> list[TurnRecord]:
        rows = self._conn.execute(
            """
            SELECT session_id, seq, model, tokens_in, tokens_out, cost_usd, created_at
            FROM turns WHERE session_id = ? ORDER BY seq ASC
            """,
            (session_id,),
        ).fetchall()
        return [
            TurnRecord(
                session_id=r["session_id"],
                seq=int(r["seq"]),
                model=r["model"],
                tokens_in=int(r["tokens_in"]),
                tokens_out=int(r["tokens_out"]),
                cost_usd=float(r["cost_usd"]),
                created_at=int(r["created_at"]),
            )
            for r in rows
        ]

    def get_daily_spend_usd(self, since_epoch_ms: int) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM turns WHERE created_at >= ?",
            (since_epoch_ms,),
        ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def record_escalation(self, esc: EscalationRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO escalations
            (session_id, turn, level, from_model, to_model, trigger, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                esc.session_id,
                esc.turn,
                esc.level,
                esc.from_model,
                esc.to_model,
                esc.trigger,
                esc.created_at,
            ),
        )
        self._conn.commit()

    def get_escalations(self, session_id: str) -> list[EscalationRecord]:
        rows = self._conn.execute(
            """
            SELECT session_id, turn, level, from_model, to_model, trigger, created_at
            FROM escalations WHERE session_id = ? ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
        return [
            EscalationRecord(
                session_id=r["session_id"],
                turn=int(r["turn"]),
                level=int(r["level"]),
                from_model=r["from_model"],
                to_model=r["to_model"],
                trigger=r["trigger"],
                created_at=int(r["created_at"]),
            )
            for r in rows
        ]

    def record_checkpoint(self, cp: CheckpointRecord) -> None:
        self._conn.execute(
            "INSERT INTO checkpoints (session_id, git_sha, created_at) VALUES (?, ?, ?)",
            (cp.session_id, cp.git_sha, cp.created_at),
        )
        self._conn.execute(
            "UPDATE sessions SET checkpoint_sha = ? WHERE id = ?",
            (cp.git_sha, cp.session_id),
        )
        self._conn.commit()

    def get_checkpoints(self, session_id: str) -> list[CheckpointRecord]:
        rows = self._conn.execute(
            "SELECT session_id, git_sha, created_at FROM checkpoints WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [
            CheckpointRecord(
                session_id=r["session_id"],
                git_sha=r["git_sha"],
                created_at=int(r["created_at"]),
            )
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()
