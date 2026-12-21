"""
Module `slapcrt.core.plan_tool` — explicit structured planning tool (`update_plan`).

Optional for simple prompts, but once an agent creates a plan during a multi-step task,
`ValidationGate.completion_gate` verifies that every step has reached `done` or `skipped`
before allowing the session to transition to `COMPLETED`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..toolkit.tool import Tool, ToolContext, ToolExecutionOutput
from .session import PlanStep, SessionController


class PlanStepInput(BaseModel):
    title: str = Field(description="Short imperative title of the step")
    status: Literal["pending", "in_progress", "done", "skipped"] = Field(
        description="Current status of this step"
    )


class UpdatePlanInput(BaseModel):
    steps: list[PlanStepInput] = Field(
        description="Complete ordered list of steps representing the current task plan"
    )


def create_plan_tool(session: SessionController) -> Tool[Any]:
    """Creates the `update_plan` tool bound to the active `SessionController`."""

    async def _execute(inp: UpdatePlanInput, _ctx: ToolContext) -> ToolExecutionOutput:
        steps = [PlanStep(title=s.title, status=s.status) for s in inp.steps]
        session.update_plan(steps)
        done_count = sum(1 for s in steps if s.status in ("done", "skipped"))
        lines = [f"Plan updated ({done_count}/{len(steps)} completed):"]
        for idx, s in enumerate(steps, start=1):
            lines.append(f"  {idx}. [{s.status}] {s.title}")
        return ToolExecutionOutput(output="\n".join(lines))

    return Tool(
        name="update_plan",
        description=(
            "Create or update a structured multi-step plan for complex coding tasks. "
            "Once created, all steps must be marked 'done' or 'skipped' before task completion."
        ),
        schema=UpdatePlanInput,
        is_concurrency_safe=lambda _i: False,
        execute=_execute,
    )
