"""
Module `slapcrt.evals.regression` — baseline regression detection and failure-to-task capture.

1. `RegressionDetector`: compares a fresh `EvalRunReport` against a saved baseline dict and flags:
   - `REGRESSION`: task passed in baseline and failed now (`PASS -> FAIL`),
   - `FIXED`: task failed in baseline and passes now (`FAIL -> PASS`),
   - `COST_SPIKE`: task still passes, but USD cost increased beyond threshold (default +25%),
   - `STABLE`: consistent status and cost,
   - `NEW`: task not present in baseline.
2. `capture_session_to_task`: converts any failed `.jsonl` event log into a reusable regression
   task JSON file so production failures become permanent regression tests.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .runner import EvalRunReport
from .telemetry import TrajectoryAnalyzer

RegressionStatus = Literal["REGRESSION", "FIXED", "COST_SPIKE", "STABLE", "NEW"]


@dataclass(slots=True)
class TaskRegressionDiff:
    """Comparison outcome for a single task against its baseline record."""

    task_id: str
    status: RegressionStatus
    baseline_passed: bool | None
    current_passed: bool
    baseline_cost_usd: float | None
    current_cost_usd: float
    cost_delta_pct: float | None
    details: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RegressionReport:
    """Full regression diff report against a named baseline."""

    baseline_name: str
    baseline_run_id: str
    current_run_id: str
    diffs: list[TaskRegressionDiff]

    @property
    def has_regressions(self) -> bool:
        return any(d.status == "REGRESSION" for d in self.diffs)

    @property
    def regression_count(self) -> int:
        return sum(1 for d in self.diffs if d.status == "REGRESSION")

    @property
    def fixed_count(self) -> int:
        return sum(1 for d in self.diffs if d.status == "FIXED")

    @property
    def cost_spike_count(self) -> int:
        return sum(1 for d in self.diffs if d.status == "COST_SPIKE")

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "baseline_run_id": self.baseline_run_id,
            "current_run_id": self.current_run_id,
            "has_regressions": self.has_regressions,
            "regression_count": self.regression_count,
            "fixed_count": self.fixed_count,
            "cost_spike_count": self.cost_spike_count,
            "diffs": [d.to_dict() for d in self.diffs],
        }


class RegressionDetector:
    """Compares an evaluation run against a saved baseline to catch regressions and cost spikes."""

    def __init__(self, cost_spike_threshold_pct: float = 25.0) -> None:
        self._cost_spike_threshold_pct = cost_spike_threshold_pct

    def compare(
        self,
        baseline_name: str,
        baseline_dict: dict[str, Any],
        current: EvalRunReport,
    ) -> RegressionReport:
        base_by_id: dict[str, dict[str, Any]] = {
            str(r["task_id"]): r for r in baseline_dict.get("results", [])
        }
        diffs: list[TaskRegressionDiff] = []

        for cur in current.results:
            cur_cost = cur.telemetry.cost_usd
            base = base_by_id.get(cur.task_id)
            if base is None:
                diffs.append(
                    TaskRegressionDiff(
                        task_id=cur.task_id,
                        status="NEW",
                        baseline_passed=None,
                        current_passed=cur.passed,
                        baseline_cost_usd=None,
                        current_cost_usd=cur_cost,
                        cost_delta_pct=None,
                        details="New task (not in baseline)",
                    )
                )
                continue

            base_passed = bool(base.get("passed", False))
            base_cost = float((base.get("telemetry") or {}).get("cost_usd", 0.0))
            delta_pct: float | None = None
            if base_cost > 0:
                delta_pct = round(((cur_cost - base_cost) / base_cost) * 100.0, 1)

            if base_passed and not cur.passed:
                status: RegressionStatus = "REGRESSION"
                details = f"PASS -> FAIL ({cur.failure_reason or 'failed'})"
            elif not base_passed and cur.passed:
                status = "FIXED"
                details = "FAIL -> PASS"
            elif (
                delta_pct is not None
                and delta_pct > self._cost_spike_threshold_pct
                and (cur_cost - base_cost) > 0.00001
            ):
                status = "COST_SPIKE"
                details = f"Cost increased +{delta_pct:.1f}% (${base_cost:.5f} -> ${cur_cost:.5f})"
            else:
                status = "STABLE"
                details = "PASS" if cur.passed else "FAIL (unchanged)"

            diffs.append(
                TaskRegressionDiff(
                    task_id=cur.task_id,
                    status=status,
                    baseline_passed=base_passed,
                    current_passed=cur.passed,
                    baseline_cost_usd=base_cost,
                    current_cost_usd=cur_cost,
                    cost_delta_pct=delta_pct,
                    details=details,
                )
            )

        return RegressionReport(
            baseline_name=baseline_name,
            baseline_run_id=str(baseline_dict.get("run_id", "unknown")),
            current_run_id=current.run_id,
            diffs=diffs,
        )


def capture_session_to_task(
    jsonl_path: str | Path,
    output_dir: str | Path,
    task_id: str | None = None,
) -> Path:
    """Converts a recorded `.jsonl` session log into a reusable regression task JSON file."""
    telemetry, events = TrajectoryAnalyzer.from_jsonl_file(jsonl_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_id = task_id or f"captured_{telemetry.session_id}"
    touched_files: dict[str, str] = {}
    for evt in events:
        if evt.get("type") == "tool_use":
            inp = evt.get("input") or {}
            path_val = inp.get("path")
            if isinstance(path_val, str) and path_val not in touched_files:
                touched_files[path_val] = "# TODO: paste initial fixture contents before failure\n"

    payload = {
        "id": resolved_id,
        "title": f"Captured regression from session {telemetry.session_id}",
        "category": "reliability",
        "prompt": telemetry.user_prompt or "Reproduce and fix the captured session issue.",
        "files": touched_files or {"example.py": "# TODO: add failing fixture\n"},
        "test_command": None,
        "expected_state": "COMPLETED",
        "tags": ["captured", "regression"],
        "source_session": {
            "session_id": telemetry.session_id,
            "original_final_state": telemetry.final_state,
            "original_halt_reason": telemetry.halt_reason,
            "original_cost_usd": telemetry.cost_usd,
            "original_turns": telemetry.turns,
            "original_models": telemetry.model_sequence,
        },
    }

    target = out_dir / f"{resolved_id}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
