"""
Module `slapcrt.core.session` — the session aggregate root and state machine (`SessionController`).

The state machine enforces legal transitions between the stages of a session's life:
- `IDLE`       -> initial state before the first prompt,
- `RUNNING`    -> the model is generating a response or tools are being executed,
- `VALIDATING` -> `ValidationGate` (Gates) independently verifies files and tests in the background,
- `ESCALATING` -> `EscalationEngine` (The Slap) raises the rigor / switches the model after an error,
- `BLOCKED`    -> waiting for a human `[Y/N]` decision on a high-risk action,
- `COMPLETED`  -> the current prompt finished successfully (the next user prompt may resume `COMPLETED -> RUNNING`),
- `HALTED`     -> the hard Circuit Breaker safety cutoff (strictly terminal state!),
- `FAILED`     -> unhandled execution error (strictly terminal state!).
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from ..providers.types import AbortSignal, ChatMessage
from .events import HaltReason, SessionEvent, SessionState
from .persistence import (
    CheckpointRecord,
    EventLog,
    SessionRecord,
    SqliteSessionRepository,
    TurnRecord,
)

LEGAL_TRANSITIONS: dict[SessionState, set[SessionState]] = {
    "IDLE": {"RUNNING", "HALTED"},
    "RUNNING": {
        "VALIDATING",
        "ESCALATING",
        "BLOCKED",
        "PAUSED",
        "COMPLETED",
        "HALTED",
        "FAILED",
    },
    "VALIDATING": {"RUNNING", "ESCALATING", "COMPLETED", "HALTED", "FAILED"},
    "ESCALATING": {"RUNNING", "HALTED", "FAILED"},
    "BLOCKED": {"RUNNING", "HALTED"},
    "PAUSED": {"RUNNING", "HALTED"},
    "COMPLETED": {"RUNNING", "HALTED"},
    "HALTED": set(),
    "FAILED": set(),
}


PlanStepStatus = Literal["pending", "in_progress", "done", "skipped"]


@dataclass(slots=True)
class PlanStep:
    """Single step in an explicit agent execution plan tracked by `SessionController`."""

    title: str
    status: PlanStepStatus = "pending"


@dataclass(slots=True)
class SessionUsageTotals:
    """Accumulated counters for turns, tokens and USD cost in the current session."""

    turns: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


class SessionController:
    """Manages session state, message history, the abort signal and event recording."""

    def __init__(
        self,
        session_id: str | None = None,
        title: str = "Untitled session",
        cwd: str | None = None,
        event_log: EventLog | None = None,
        repository: SqliteSessionRepository | None = None,
        on_checkpoint: Callable[[str], Awaitable[str | None]] | None = None,
        clock_ms: Callable[[], int] = _default_clock_ms,
    ) -> None:
        self._clock_ms = clock_ms
        self.id = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        self.title = title
        self.cwd = cwd or os.getcwd()
        self.messages: list[ChatMessage] = []
        self.event_log = event_log or EventLog()
        self.repository = repository
        self._on_checkpoint = on_checkpoint

        self._state: SessionState = "IDLE"
        self._escalation_level = 0
        self._checkpoint_sha: str | None = None
        self._halt_reason: HaltReason | None = None
        self._signal = AbortSignal()
        self._created_at = self._clock_ms()
        self.usage = SessionUsageTotals()
        self.plan: list[PlanStep] = []

        self._persist_session()

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def escalation_level(self) -> int:
        return self._escalation_level

    def set_escalation_level(self, level: int) -> None:
        self._escalation_level = max(0, level)

    def update_plan(self, steps: list[PlanStep]) -> None:
        """Replaces the active execution plan and emits a `plan_update` event to the `EventLog`."""
        self.plan = list(steps)
        self.emit(
            {
                "type": "plan_update",
                "turn": self.usage.turns,
                "steps": [{"title": s.title, "status": s.status} for s in self.plan],
            }
        )

    @property
    def checkpoint_sha(self) -> str | None:
        return self._checkpoint_sha

    @property
    def halt_reason(self) -> HaltReason | None:
        return self._halt_reason

    @property
    def signal(self) -> AbortSignal:
        return self._signal

    @property
    def is_terminal(self) -> bool:
        """Only `HALTED` and `FAILED` permanently block further conversation."""
        return self._state in ("HALTED", "FAILED")

    def transition(self, next_state: SessionState) -> None:
        """Changes the session state, raising `ValueError` if the transition is illegal."""
        if self._state == next_state:
            return
        allowed = LEGAL_TRANSITIONS[self._state]
        if next_state not in allowed:
            raise ValueError(f"Illegal session state transition: {self._state} -> {next_state}")
        prev = self._state
        self._state = next_state
        self._persist_session()
        self.emit(
            {
                "type": "state_change",
                "turn": self.usage.turns,
                "from": prev,
                "to": next_state,
            }
        )

    def emit(self, payload: dict[str, Any]) -> SessionEvent:
        """Fills in the timestamp and session ID and appends the event to the `EventLog`."""
        full: SessionEvent = {
            **payload,
            "t": self._clock_ms(),
            "session": self.id,
        }
        self.event_log.append(full)
        return full

    def record_turn_usage(
        self,
        seq: int,
        model: str,
        provider_id: str,
        text: str,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        cache_read_tokens: int | None = None,
        latency_ms: int | None = None,
    ) -> None:
        """Updates the session cost counters, writes a row to the `turns` table and emits `model_stream`."""
        self.usage.turns = seq
        self.usage.tokens_in += tokens_in
        self.usage.tokens_out += tokens_out
        self.usage.cost_usd = round(self.usage.cost_usd + cost_usd, 8)

        if self.repository is not None:
            self.repository.record_turn(
                TurnRecord(
                    session_id=self.id,
                    seq=seq,
                    model=model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    created_at=self._clock_ms(),
                )
            )

        payload: dict[str, Any] = {
            "type": "model_stream",
            "turn": seq,
            "model": model,
            "providerId": provider_id,
            "text": text,
            "tokensIn": tokens_in,
            "tokensOut": tokens_out,
            "costUsd": cost_usd,
        }
        if cache_read_tokens is not None:
            payload["cacheReadTokens"] = cache_read_tokens
        if latency_ms is not None:
            payload["latencyMs"] = latency_ms

        self.emit(payload)

    async def checkpoint(self, label: str = "milestone") -> str | None:
        """Creates a Git commit as a checkpoint and records its SHA hash in SQLite and JSONL."""
        if self._on_checkpoint is None:
            return None
        sha = await self._on_checkpoint(label)
        if sha:
            self._checkpoint_sha = sha
            if self.repository is not None:
                self.repository.record_checkpoint(
                    CheckpointRecord(
                        session_id=self.id, git_sha=sha, created_at=self._clock_ms()
                    )
                )
            self._persist_session()
            self.emit(
                {
                    "type": "checkpoint",
                    "turn": self.usage.turns,
                    "sha": sha,
                    "label": label,
                }
            )
        return sha

    async def halt(self, reason: HaltReason, details: str | None = None) -> None:
        """
        Immediate emergency cutoff `Circuit Breaker` (`HALTED`):
        1. Fires the `AbortSignal` (kills the HTTP stream and subprocesses),
        2. Creates a rescue Git commit (`checkpoint`),
        3. Switches the state to `HALTED` and records a `circuit_breaker` event.
        """
        if self._state == "HALTED":
            return
        self._halt_reason = reason
        msg = f"HALTED: {reason}" + (f" ({details})" if details else "")
        self._signal.abort(msg)

        sha: str | None = None
        try:
            sha = await self.checkpoint(f"halt:{reason}")
        except Exception:
            pass

        if not self.is_terminal:
            self.transition("HALTED")

        self.emit(
            {
                "type": "circuit_breaker",
                "turn": self.usage.turns,
                "reason": reason,
                "details": details,
                "checkpointSha": sha or self._checkpoint_sha,
            }
        )

    def _persist_session(self) -> None:
        if self.repository is not None:
            self.repository.save_session(
                SessionRecord(
                    id=self.id,
                    title=self.title,
                    cwd=self.cwd,
                    state=self._state,
                    created_at=self._created_at,
                    checkpoint_sha=self._checkpoint_sha,
                )
            )
