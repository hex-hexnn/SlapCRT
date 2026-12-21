"""
Module `slapcrt.core.validation` — deterministic validation gate (`ValidationGate` — Gates / Guardrails).

Silent failures are one of the most common defects of coding agents: the model declares "100% done!",
while the unit tests are red. That is why `ValidationGate` NEVER takes the model's word for it:
1. `post_tools`: after every `write_file` / `edit_file` it physically checks on disk that the file exists
   and is larger than 0 bytes, and that the tool did not return `is_error=True`.
2. `completion_gate`: when the model tries to finish the task with a "Done!" text, the gate:
   - verifies that the required files exist (`required_files`),
   - parses and checks the required JSON keys (`require_json_output` + `required_json_keys`),
   - runs the real test command in the background (`completion_test_command`, e.g. `pytest`).
   As long as the test exit code != 0, the session CANNOT move to `COMPLETED`, and the **The Slap** mechanism escalates the rigor!
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..toolkit.executor import ToolCallRequest, ToolCallResult
from ..toolkit.policy import PolicyEngine
from ..toolkit.sandbox import SandboxRunner, resolve_sandboxed_path
from .events import GateKind

FENCED_JSON_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.I)
PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed\b", re.I)
PYTEST_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error|errors)\b", re.I)
PYTEST_FAILED_LINE_RE = re.compile(r"^FAILED\s+(.+)$", re.M)
UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\b", re.I)
UNITTEST_FAIL_RE = re.compile(r"(?:failures|errors)=(\d+)", re.I)


@dataclass(slots=True)
class ParsedTestSummary:
    """Structured test count snapshot parsed from pytest/unittest output for delta tracking."""

    passed: int
    failed: int
    failed_names: list[str]

    @property
    def total(self) -> int:
        return self.passed + self.failed


def _parse_test_summary(output: str) -> ParsedTestSummary | None:
    """Extracts passed/failed counts and failing test identifiers from pytest or unittest output."""
    passed = 0
    failed = 0
    failed_names = [m.group(1).strip() for m in PYTEST_FAILED_LINE_RE.finditer(output)]

    p_match = PYTEST_PASSED_RE.search(output)
    f_matches = PYTEST_FAILED_RE.findall(output)
    if p_match or f_matches:
        passed = int(p_match.group(1)) if p_match else 0
        failed = sum(int(x) for x in f_matches)
        return ParsedTestSummary(passed=passed, failed=failed, failed_names=failed_names[:10])

    u_ran = UNITTEST_RAN_RE.search(output)
    if u_ran:
        total = int(u_ran.group(1))
        failed = sum(int(x) for x in UNITTEST_FAIL_RE.findall(output))
        passed = max(0, total - failed)
        return ParsedTestSummary(passed=passed, failed=failed, failed_names=failed_names[:10])

    return None


@dataclass(slots=True)
class GateVerdict:
    passed: bool
    gate: GateKind
    details: str | None = None
    made_progress: bool = False


@dataclass(slots=True)
class GateRulesConfig:
    cwd: str
    completion_test_command: str | None = None
    run_tests_after_file_edits: bool = False
    require_json_output: bool = False
    required_json_keys: list[str] | None = None
    required_files: list[str] | None = None
    verify_files_on_disk: bool = True
    policy: PolicyEngine | None = None


class ValidationGate:
    """Deterministic validation gates (Gates) that verify the effects of the agent's actions."""

    def __init__(
        self, config: GateRulesConfig, runner: SandboxRunner | None = None
    ) -> None:
        self._config = config
        self._runner = runner or SandboxRunner()
        self._last_test_summary: ParsedTestSummary | None = None

    def reset_test_history(self) -> None:
        self._last_test_summary = None

    def get_rules(self) -> GateRulesConfig:
        return self._config

    def update_rules(self, **patch: Any) -> None:
        for key, value in patch.items():
            if hasattr(self._config, key):
                setattr(self._config, key, value)

    def pre_tool(self, tool_name: str, tool_input: dict[str, Any]) -> bool:
        if self._config.policy is None:
            return True
        verdict = self._config.policy.evaluate(tool_name, tool_input, self._config.cwd)
        return verdict.decision in ("allow", "ask")

    async def post_tool(
        self, call: ToolCallRequest, result: ToolCallResult
    ) -> GateVerdict:
        if result.is_error:
            return GateVerdict(
                passed=False,
                gate="post_tool",
                details=f'Tool "{call.name}" failed: {result.output[:400]}',
            )

        if (
            self._config.verify_files_on_disk
            and call.name in ("write_file", "edit_file")
            and isinstance(call.input.get("path"), str)
        ):
            rel_path = call.input["path"]
            try:
                full_path = resolve_sandboxed_path(self._config.cwd, rel_path)
                if not full_path.exists():
                    return GateVerdict(
                        passed=False,
                        gate="post_tool",
                        details=f'File "{rel_path}" does not exist on disk after {call.name}.',
                    )
                if full_path.stat().st_size == 0:
                    return GateVerdict(
                        passed=False,
                        gate="post_tool",
                        details=f'File "{rel_path}" is empty (0 bytes) after {call.name}.',
                    )
            except Exception as exc:
                return GateVerdict(passed=False, gate="post_tool", details=str(exc))

        return GateVerdict(passed=True, gate="post_tool")

    async def post_tools(
        self, calls: list[ToolCallRequest], results: list[ToolCallResult]
    ) -> GateVerdict:
        calls_by_id = {c.id: c for c in calls}
        for res in results:
            call = calls_by_id.get(
                res.tool_call_id,
                ToolCallRequest(id=res.tool_call_id, name=res.tool_name, input={}),
            )
            verdict = await self.post_tool(call, res)
            if not verdict.passed:
                return verdict

        mutated_files = any(c.name in ("write_file", "edit_file") for c in calls)
        if (
            mutated_files
            and self._config.run_tests_after_file_edits
            and self._config.completion_test_command
        ):
            return await self._run_test_gate(self._config.completion_test_command)

        return GateVerdict(passed=True, gate="post_tool")

    async def completion_gate(
        self,
        final_text: str,
        plan_steps: list[Any] | None = None,
    ) -> GateVerdict:
        # 0. Check explicit plan completion (only when the agent created a plan)
        if plan_steps:
            unfinished = [
                getattr(s, "title", s.get("title", "unnamed") if isinstance(s, dict) else str(s))
                for s in plan_steps
                if (getattr(s, "status", s.get("status") if isinstance(s, dict) else None))
                not in ("done", "skipped")
            ]
            if unfinished:
                preview = "; ".join(unfinished[:5])
                return GateVerdict(
                    passed=False,
                    gate="completion",
                    details=(
                        f"Plan still has {len(unfinished)} unfinished step(s): {preview}. "
                        "Finish them and update the plan with `update_plan` before completing."
                    ),
                )

        # 1. Check the required output files
        if self._config.required_files:
            base = Path(self._config.cwd)
            for rel_file in self._config.required_files:
                target = (base / rel_file).resolve()
                if not target.exists() or target.stat().st_size == 0:
                    return GateVerdict(
                        passed=False,
                        gate="completion",
                        details=f'Required output file "{rel_file}" is missing or empty.',
                    )

        # 2. Check the JSON format and keys
        if self._config.require_json_output:
            candidate = _extract_json_candidate(final_text)
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError as exc:
                return GateVerdict(
                    passed=False,
                    gate="json",
                    details=f"Final output must be valid JSON ({exc}).",
                )

            if self._config.required_json_keys:
                if not isinstance(parsed, dict):
                    return GateVerdict(
                        passed=False,
                        gate="json",
                        details="Final JSON output must be a JSON object.",
                    )
                for req_key in self._config.required_json_keys:
                    if req_key not in parsed:
                        return GateVerdict(
                            passed=False,
                            gate="json",
                            details=f'Final JSON output is missing required key "{req_key}".',
                        )

        # 3. Run the deterministic tests in the background
        if self._config.completion_test_command:
            return await self._run_test_gate(self._config.completion_test_command)

        return GateVerdict(passed=True, gate="completion")

    async def _run_test_gate(self, command: str) -> GateVerdict:
        res = await self._runner.run_shell(command, cwd=self._config.cwd, timeout_sec=60.0)
        combined_full = "\n".join(p for p in (res.stdout.strip(), res.stderr.strip()) if p)
        if res.exit_code != 0:
            cur = _parse_test_summary(combined_full)
            prev = self._last_test_summary
            made_progress = False
            delta_header = ""

            if cur is not None:
                self._last_test_summary = cur
                if prev is not None:
                    if cur.passed > prev.passed or (
                        cur.total == prev.total and cur.failed < prev.failed
                    ):
                        made_progress = True
                        delta_header = (
                            f"[PROGRESS: {prev.passed}/{prev.total} -> {cur.passed}/{cur.total} passed, "
                            f"{cur.failed} remaining] "
                        )
                    elif cur.passed < prev.passed or cur.failed > prev.failed:
                        delta_header = (
                            f"[REGRESSION: {prev.passed}/{prev.total} -> {cur.passed}/{cur.total} passed] "
                        )
                    else:
                        delta_header = (
                            f"[NO PROGRESS: still {cur.passed}/{cur.total} passed, {cur.failed} failed] "
                        )
                else:
                    delta_header = f"[{cur.passed}/{cur.total} passed, {cur.failed} failed] "

                if cur.failed_names:
                    failed_list = "\n".join(f"- {name}" for name in cur.failed_names)
                    tail_err = combined_full[-450:]
                    details = (
                        f"Test gate failed (exit {res.exit_code}) {delta_header}\n"
                        f"Failing tests:\n{failed_list}\n\nTail:\n{tail_err}"
                    )
                    return GateVerdict(
                        passed=False,
                        gate="tests",
                        details=details[:1000],
                        made_progress=made_progress,
                    )

            return GateVerdict(
                passed=False,
                gate="tests",
                details=f"Test gate failed (exit {res.exit_code}) {delta_header}{combined_full[:750] or command}",
                made_progress=made_progress,
            )

        self._last_test_summary = None
        return GateVerdict(passed=True, gate="tests")


def _extract_json_candidate(text: str) -> str:
    trimmed = text.strip()
    m = FENCED_JSON_RE.match(trimmed)
    return m.group(1).strip() if m else trimmed
