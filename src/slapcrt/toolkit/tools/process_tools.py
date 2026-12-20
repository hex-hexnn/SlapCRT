"""
Process tools: `bash`, `git`, `test_runner`.
- `bash` automatically informs the model when running on Windows PowerShell 5.1,
  avoiding common POSIX syntax mistakes like `&&` or `ls -la`.
- `git` marks read-only commands (`status`, `diff`, `log`, `rev-parse`) as concurrency-safe.
- `test_runner` executes project tests and returns a deterministic exit code.
"""

from __future__ import annotations

import sys
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..sandbox import SandboxRunner
from ..tool import Tool, ToolContext, ToolExecutionOutput

READ_ONLY_GIT_ACTIONS = {"status", "diff", "log", "rev-parse"}


class BashInput(BaseModel):
    command: str = Field(description="Shell command to run inside the workspace")
    timeoutMs: int | None = Field(
        default=None, description="Optional timeout in milliseconds (default 30000)"
    )


class GitInput(BaseModel):
    action: Literal["status", "diff", "log", "rev-parse", "add", "commit"] = Field(
        description="Git operation to perform"
    )
    args: list[str] | None = Field(
        default=None, description="Additional arguments (e.g., ['-m', 'msg'])"
    )


class TestRunnerInput(BaseModel):
    command: str | None = Field(
        default=None,
        description="Optional test command override; defaults to workspace configured test command",
    )
    timeoutMs: int | None = Field(default=None, description="Optional timeout in milliseconds")


def create_bash_tool(runner: SandboxRunner | None = None) -> Tool[Any]:
    sb = runner or SandboxRunner()
    is_win = sys.platform == "win32"

    async def _execute(inp: BashInput, ctx: ToolContext) -> ToolExecutionOutput:
        timeout_sec = (inp.timeoutMs / 1000.0) if inp.timeoutMs else None
        res = await sb.run_shell(
            inp.command, cwd=ctx.cwd, timeout_sec=timeout_sec, signal=ctx.signal
        )
        sections = [f"exit_code: {res.exit_code}"]
        if res.stdout.strip():
            sections.append(f"stdout:\n{res.stdout.rstrip()}")
        if res.stderr.strip():
            sections.append(f"stderr:\n{res.stderr.rstrip()}")
        return ToolExecutionOutput(
            output="\n".join(sections),
            is_error=(res.exit_code != 0),
            metadata={"exitCode": res.exit_code, "timedOut": res.timed_out},
        )

    return Tool(
        name="bash",
        description=(
            "Execute a Windows PowerShell 5.1 command inside the workspace (use ';' instead of '&&', "
            "and PowerShell cmdlets instead of POSIX flags like 'ls -la' or 'head')."
            if is_win
            else "Execute a shell command inside the workspace directory."
        ),
        schema=BashInput,
        is_concurrency_safe=lambda _inp: False,
        execute=_execute,
    )


def create_git_tool(runner: SandboxRunner | None = None) -> Tool[Any]:
    sb = runner or SandboxRunner()

    async def _execute(inp: GitInput, ctx: ToolContext) -> ToolExecutionOutput:
        extra = list(inp.args or [])
        for arg in extra:
            if arg in ("--force", "-f", "--hard"):
                return ToolExecutionOutput(
                    output=f'Destructive git flag "{arg}" is blocked in structured git tool.',
                    is_error=True,
                )
        res = await sb.run_binary("git", [inp.action, *extra], cwd=ctx.cwd, signal=ctx.signal)
        parts = [p for p in (res.stdout.rstrip(), res.stderr.rstrip()) if p]
        output = "\n".join(parts) if parts else f"(git {inp.action} exited with {res.exit_code})"
        return ToolExecutionOutput(output=output, is_error=(res.exit_code != 0))

    return Tool(
        name="git",
        description="Run structured Git commands inside the workspace.",
        schema=GitInput,
        is_concurrency_safe=lambda inp: inp.action in READ_ONLY_GIT_ACTIONS,
        execute=_execute,
    )


def create_test_runner_tool(
    default_command: str = "pytest", runner: SandboxRunner | None = None
) -> Tool[Any]:
    sb = runner or SandboxRunner()

    async def _execute(inp: TestRunnerInput, ctx: ToolContext) -> ToolExecutionOutput:
        cmd = inp.command or default_command
        timeout_sec = (inp.timeoutMs / 1000.0) if inp.timeoutMs else 60.0
        res = await sb.run_shell(cmd, cwd=ctx.cwd, timeout_sec=timeout_sec, signal=ctx.signal)
        passed = res.exit_code == 0
        lines = [
            f"status: {'PASS' if passed else 'FAIL'} (exit_code={res.exit_code})",
            *(p for p in (res.stdout.rstrip(), res.stderr.rstrip()) if p),
        ]
        return ToolExecutionOutput(
            output="\n".join(lines),
            is_error=(not passed),
            metadata={"passed": passed, "exitCode": res.exit_code},
        )

    return Tool(
        name="test_runner",
        description="Run automated project tests and return pass/fail status and logs.",
        schema=TestRunnerInput,
        is_concurrency_safe=lambda _inp: False,
        execute=_execute,
    )
