"""
Module `slapcrt.evals.store` — persistent SQLite + JSON history for evaluation runs and baselines.

Stores every evaluation run (`eval_runs` + `eval_task_results` + `eval_baselines`) inside
`.slapcrt/evals/evals.sqlite` along with full JSON snapshots, enabling deterministic regression
detection across prompt, tool, or routing changes.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .runner import EvalRunReport


class EvalStore:
    """SQLite + JSON persistence layer for evaluation history and named baselines."""

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._base_dir / "evals.sqlite"
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        self._conn.executescript(
            """
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS eval_runs (
              run_id TEXT PRIMARY KEY,
              created_at INTEGER NOT NULL,
              mode TEXT NOT NULL,
              strategy TEXT NOT NULL,
              total_tasks INTEGER NOT NULL,
              passed_tasks INTEGER NOT NULL,
              pass_rate REAL NOT NULL,
              total_cost_usd REAL NOT NULL,
              total_tokens_in INTEGER NOT NULL,
              total_tokens_out INTEGER NOT NULL,
              total_cache_read INTEGER NOT NULL,
              total_turns INTEGER NOT NULL,
              total_escalations INTEGER NOT NULL,
              total_duration_ms INTEGER NOT NULL,
              report_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS eval_baselines (
              name TEXT PRIMARY KEY,
              run_id TEXT NOT NULL,
              updated_at INTEGER NOT NULL,
              FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
            );
            """
        )
        self._conn.commit()

    def save_run(self, report: EvalRunReport, baseline_name: str | None = None) -> Path:
        """Persists an evaluation run to SQLite and writes a JSON snapshot to disk."""
        payload = report.to_dict(include_events=False)
        raw_json = json.dumps(payload, indent=2)

        self._conn.execute(
            """
            INSERT OR REPLACE INTO eval_runs (
              run_id, created_at, mode, strategy, total_tasks, passed_tasks, pass_rate,
              total_cost_usd, total_tokens_in, total_tokens_out, total_cache_read,
              total_turns, total_escalations, total_duration_ms, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.run_id,
                report.created_at,
                report.mode,
                report.strategy,
                report.total_tasks,
                report.passed_tasks,
                report.pass_rate,
                report.total_cost_usd,
                report.total_tokens_in,
                report.total_tokens_out,
                report.total_cache_read,
                report.total_turns,
                report.total_escalations,
                report.total_duration_ms,
                raw_json,
            ),
        )
        if baseline_name:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO eval_baselines (name, run_id, updated_at)
                VALUES (?, ?, ?)
                """,
                (baseline_name, report.run_id, report.created_at),
            )
        self._conn.commit()

        json_path = self._base_dir / "runs" / report.run_id / "summary.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(raw_json, encoding="utf-8")
        return json_path

    def get_baseline(self, name: str) -> dict[str, Any] | None:
        """Loads the saved report dict for a named baseline (or `None` if not found)."""
        row = self._conn.execute(
            """
            SELECT r.report_json
            FROM eval_baselines b
            JOIN eval_runs r ON r.run_id = b.run_id
            WHERE b.name = ?
            """,
            (name,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(str(row["report_json"]))

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Returns recent evaluation runs ordered newest first."""
        rows = self._conn.execute(
            """
            SELECT run_id, created_at, mode, strategy, total_tasks, passed_tasks,
                   pass_rate, total_cost_usd, total_turns, total_escalations
            FROM eval_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
