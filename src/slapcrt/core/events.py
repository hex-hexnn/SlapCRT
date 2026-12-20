"""
Module `slapcrt.core.events` — the session event contract (Event Sourcing).

Every change in the system (user message, model response, tool invocation, ValidationGate verdict,
The Slap escalation or Circuit Breaker emergency cutoff) is represented as a JSON dictionary
`SessionEvent`. The same event stream simultaneously drives:
1. The persistent file `.slapcrt/events/<session_id>.jsonl` (append-only source of truth),
2. The reactive `HarnessClient` bridge in the TUI layer,
3. Deterministic assertions in unit and E2E tests.
"""

from __future__ import annotations

from typing import Any, Literal

SessionState = Literal[
    "IDLE",
    "RUNNING",
    "VALIDATING",
    "ESCALATING",
    "BLOCKED",
    "PAUSED",
    "COMPLETED",
    "HALTED",
    "FAILED",
]

HaltReason = Literal[
    "budget_exceeded",
    "daily_budget_exceeded",
    "max_turns_exceeded",
    "loop_detected",
    "dangerous_command",
    "ladder_exhausted",
    "permission_denied",
    "user_abort",
]

GateKind = Literal["pre_tool", "post_tool", "completion", "tests", "json"]

SessionEvent = dict[str, Any]
