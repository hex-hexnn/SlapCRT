"""
Module `slapcrt.core.budget` — budget and limits guard (`BudgetGuard`).

Protection against uncontrolled token burn:
- `max_cost_usd`: hard cost limit for the current session,
- `daily_cap_usd`: daily spending limit, summed from the SQLite database across all sessions of a given UTC day,
- `max_total_tokens`: limit on the sum of input and output tokens,
- `max_turns`: limit on loop steps,
- integration with `LoopDetector`.
Exceeding any limit returns `ok=False`, which immediately triggers the `Circuit Breaker` (`HALTED`) with a Git checkpoint.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from ..toolkit.executor import ToolCallRequest, ToolCallResult
from .events import HaltReason
from .loop_detect import LoopDetector
from .persistence import SqliteSessionRepository
from .session import SessionUsageTotals


@dataclass(slots=True)
class BudgetLimits:
    max_cost_usd: float | None = None
    daily_cap_usd: float | None = None
    max_total_tokens: int | None = None
    max_turns: int | None = None
    max_identical_calls: int = 3
    max_identical_outputs: int = 3
    detect_ping_pong: bool = True
    repository: SqliteSessionRepository | None = None
    clock_ms: Callable[[], int] = lambda: int(time.time() * 1000)


@dataclass(slots=True)
class BudgetCheckVerdict:
    ok: bool
    reason: HaltReason | None = None
    details: str | None = None


class BudgetGuard:
    """Verifies financial and token limits as well as loops before and after every model turn."""

    def __init__(self, limits: BudgetLimits | None = None) -> None:
        self.limits = limits or BudgetLimits()
        self._loop_detector = LoopDetector(
            max_identical_calls=self.limits.max_identical_calls,
            max_identical_outputs=self.limits.max_identical_outputs,
            detect_ping_pong=self.limits.detect_ping_pong,
        )

    def check_before_turn(self, turn: int, totals: SessionUsageTotals) -> BudgetCheckVerdict:
        if self.limits.max_turns is not None and turn > self.limits.max_turns:
            return BudgetCheckVerdict(
                ok=False,
                reason="max_turns_exceeded",
                details=f"Turn {turn} exceeds maxTurns ({self.limits.max_turns})",
            )
        return self._evaluate_spend_and_tokens(totals)

    def check_after_turn(self, turn: int, totals: SessionUsageTotals) -> BudgetCheckVerdict:
        if self.limits.max_turns is not None and turn > self.limits.max_turns:
            return BudgetCheckVerdict(
                ok=False,
                reason="max_turns_exceeded",
                details=f"Turn {turn} exceeds maxTurns ({self.limits.max_turns})",
            )
        return self._evaluate_spend_and_tokens(totals)

    def check_tool_loop(
        self,
        calls: list[ToolCallRequest],
        results: list[ToolCallResult] | None = None,
    ) -> BudgetCheckVerdict:
        if results is None:
            call_check = self._loop_detector.record_calls(calls)
            if call_check.loop_detected:
                return BudgetCheckVerdict(
                    ok=False, reason="loop_detected", details=call_check.details
                )
            return BudgetCheckVerdict(ok=True)

        res_check = self._loop_detector.record_results(results)
        if res_check.loop_detected:
            return BudgetCheckVerdict(ok=False, reason="loop_detected", details=res_check.details)
        return BudgetCheckVerdict(ok=True)

    def _evaluate_spend_and_tokens(self, totals: SessionUsageTotals) -> BudgetCheckVerdict:
        total_tokens = totals.tokens_in + totals.tokens_out
        if self.limits.max_total_tokens is not None and total_tokens > self.limits.max_total_tokens:
            return BudgetCheckVerdict(
                ok=False,
                reason="budget_exceeded",
                details=f"Token usage ({total_tokens}) exceeded maxTotalTokens ({self.limits.max_total_tokens})",
            )

        if self.limits.max_cost_usd is not None and totals.cost_usd > self.limits.max_cost_usd:
            return BudgetCheckVerdict(
                ok=False,
                reason="budget_exceeded",
                details=f"Run cost (${totals.cost_usd:.4f}) exceeded maxCostUsd (${self.limits.max_cost_usd:.4f})",
            )

        if self.limits.daily_cap_usd is not None:
            start_of_day = self._start_of_utc_day_ms()
            daily_total = (
                self.limits.repository.get_daily_spend_usd(start_of_day)
                if self.limits.repository is not None
                else totals.cost_usd
            )
            if daily_total > self.limits.daily_cap_usd:
                return BudgetCheckVerdict(
                    ok=False,
                    reason="daily_budget_exceeded",
                    details=f"Daily spend (${daily_total:.4f}) exceeded dailyCapUsd (${self.limits.daily_cap_usd:.4f})",
                )

        return BudgetCheckVerdict(ok=True)

    def _start_of_utc_day_ms(self) -> int:
        now_sec = self.limits.clock_ms() / 1000.0
        dt = datetime.fromtimestamp(now_sec, tz=UTC)
        midnight = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
        return int(midnight.timestamp() * 1000)
