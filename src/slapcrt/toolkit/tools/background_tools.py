"""
Background process tools: `bg_start`, `bg_logs`, `bg_stop`.

Backed by `BackgroundProcessManager` so long-running processes (e.g. local HTTP servers,
dev watchers) have bounded log buffers and are automatically killed on session abort or close.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..background import BackgroundProcessManager
from ..tool import Tool, ToolContext, ToolExecutionOutput


class BgStartInput(BaseModel):
    command: str = Field(description="Long-running shell command to launch in the background")
    label: str | None = Field(default=None, description="Optional short label for this process")


class BgLogsInput(BaseModel):
    procId: str = Field(description="Process ID returned by bg_start (e.g. 'bg_1a2b3c')")
    tailLines: int | None = Field(
        default=40, description="Number of most recent log lines to return (default 40)"
    )


class BgStopInput(BaseModel):
    procId: str = Field(description="Process ID returned by bg_start to terminate")


def create_background_tools(manager: BackgroundProcessManager) -> list[Tool[Any]]:
    """Returns `[bg_start, bg_logs, bg_stop]` bound to the given `BackgroundProcessManager`."""

    async def _start(inp: BgStartInput, ctx: ToolContext) -> ToolExecutionOutput:
        try:
            managed = await manager.start(
                command=inp.command, cwd=ctx.cwd, label=inp.label, signal=ctx.signal
            )
            return ToolExecutionOutput(
                output=(
                    f"Started background process {managed.id} ({managed.status_label})\n"
                    f"command: {managed.command}"
                ),
                metadata={"procId": managed.id, "pid": managed.process.pid},
            )
        except Exception as exc:
            return ToolExecutionOutput(output=f"Failed to start background process: {exc}", is_error=True)

    async def _logs(inp: BgLogsInput, _ctx: ToolContext) -> ToolExecutionOutput:
        try:
            managed, lines = manager.get_logs(inp.procId, tail_lines=inp.tailLines or 40)
            body = "\n".join(lines) if lines else "(no output yet)"
            return ToolExecutionOutput(
                output=f"process: {managed.id} [{managed.status_label}]\n{body}"
            )
        except KeyError as exc:
            return ToolExecutionOutput(output=str(exc), is_error=True)

    async def _stop(inp: BgStopInput, _ctx: ToolContext) -> ToolExecutionOutput:
        try:
            managed, tail = await manager.stop(inp.procId)
            body = "\n".join(tail) if tail else "(no output)"
            return ToolExecutionOutput(
                output=f"Stopped {managed.id} [{managed.status_label}]\n{body}"
            )
        except KeyError as exc:
            return ToolExecutionOutput(output=str(exc), is_error=True)

    return [
        Tool(
            name="bg_start",
            description="Start a long-running background process (e.g. dev server) inside the workspace.",
            schema=BgStartInput,
            is_concurrency_safe=lambda _i: False,
            execute=_start,
            deferred=True,
            category="background",
        ),
        Tool(
            name="bg_logs",
            description="Check status and read recent stdout/stderr logs of a background process.",
            schema=BgLogsInput,
            is_concurrency_safe=lambda _i: True,
            execute=_logs,
            deferred=True,
            category="background",
        ),
        Tool(
            name="bg_stop",
            description="Stop a running background process started with bg_start.",
            schema=BgStopInput,
            is_concurrency_safe=lambda _i: False,
            execute=_stop,
            deferred=True,
            category="background",
        ),
    ]
