"""
Module `slapcrt.core.loop_detect` — agent loop detector (`LoopDetector`).

Infinite loops are the most expensive failure of production agents: repeating the same failed
tool call 200 times can burn through the API budget with no progress at all.
This module catches 3 loop patterns before they burn the budget:
1. N identical calls to the same tool with the same arguments in a row (default 3),
2. N identical tool responses in a row (no progress whatsoever),
3. A ping-pong oscillation `A -> B -> A -> B` (e.g. alternately reading two files forever).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..toolkit.executor import ToolCallRequest, ToolCallResult


@dataclass(slots=True)
class LoopDetectionResult:
    loop_detected: bool
    details: str | None = None


class LoopDetector:
    """Tracks the signatures of tool calls and results within a session."""

    def __init__(
        self,
        max_identical_calls: int = 3,
        max_identical_outputs: int = 3,
        detect_ping_pong: bool = True,
    ) -> None:
        self._max_identical_calls = max_identical_calls
        self._max_identical_outputs = max_identical_outputs
        self._detect_ping_pong = detect_ping_pong
        self._call_history: list[str] = []
        self._output_history: list[str] = []

    def record_calls(self, calls: list[ToolCallRequest]) -> LoopDetectionResult:
        sig = "|".join(f"{c.name}:{json.dumps(c.input, sort_keys=True)}" for c in calls)
        self._call_history.append(sig)

        if self._has_consecutive_tail(self._call_history, self._max_identical_calls):
            return LoopDetectionResult(
                loop_detected=True,
                details=f"Identical tool call repeated {self._max_identical_calls} times: {sig[:120]}",
            )

        if self._detect_ping_pong and len(self._call_history) >= 4:
            a1, b1, a2, b2 = self._call_history[-4:]
            if a1 != b1 and a1 == a2 and b1 == b2:
                return LoopDetectionResult(
                    loop_detected=True,
                    details=f"Alternating tool-call ping-pong loop detected ({a1[:60]} <-> {b1[:60]})",
                )

        return LoopDetectionResult(loop_detected=False)

    def record_results(self, results: list[ToolCallResult]) -> LoopDetectionResult:
        sig = "|".join(
            f"{r.tool_name}:{'ERR' if r.is_error else 'OK'}:{r.output[:256]}" for r in results
        )
        self._output_history.append(sig)

        if self._has_consecutive_tail(self._output_history, self._max_identical_outputs):
            return LoopDetectionResult(
                loop_detected=True,
                details=f"No progress: identical tool output repeated {self._max_identical_outputs} times",
            )

        return LoopDetectionResult(loop_detected=False)

    def reset(self) -> None:
        self._call_history.clear()
        self._output_history.clear()

    @staticmethod
    def _has_consecutive_tail(arr: list[str], count: int) -> bool:
        if len(arr) < count:
            return False
        target = arr[-1]
        return all(item == target for item in arr[-count:])
