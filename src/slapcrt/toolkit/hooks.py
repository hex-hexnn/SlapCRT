"""
Module `slapcrt.toolkit.hooks` — deterministic shell hooks (`PreToolUse`, `PostToolUse`, `PreCompact`).

Pattern from Claude Code: lets a team plug in custom scripts (e.g., linter, security audit)
without consuming a single token in the LLM context window. If a `PreToolUse` hook exits with
a non-zero status code, the tool invocation is blocked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .sandbox import SandboxRunner


@dataclass(slots=True)
class DeterministicHooksConfig:
    pre_tool_use_command: str | None = None
    post_tool_use_command: str | None = None
    pre_compact_command: str | None = None


class ShellHooksRunner:
    """Runs configured hook commands before/after tool calls and before context compaction."""

    def __init__(
        self,
        config: DeterministicHooksConfig | None = None,
        runner: SandboxRunner | None = None,
    ) -> None:
        self._config = config or DeterministicHooksConfig()
        self._runner = runner or SandboxRunner()

    async def run_pre_tool_use(
        self, tool_name: str, tool_input: dict[str, Any], cwd: str
    ) -> tuple[bool, str | None]:
        """Returns `(blocked, message)`."""
        if not self._config.pre_tool_use_command:
            return False, None
        res = await self._runner.run_shell(
            self._config.pre_tool_use_command,
            cwd=cwd,
            extra_env={
                "SLAPCRT_HOOK_EVENT": "PreToolUse",
                "SLAPCRT_TOOL_NAME": tool_name,
                "SLAPCRT_TOOL_INPUT": json.dumps(tool_input),
            },
        )
        if res.exit_code != 0:
            msg = (res.stderr or res.stdout or f"exit code {res.exit_code}").strip()
            return True, msg
        return False, None

    async def run_post_tool_use(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        output: str,
        is_error: bool,
        cwd: str,
    ) -> None:
        if not self._config.post_tool_use_command:
            return
        await self._runner.run_shell(
            self._config.post_tool_use_command,
            cwd=cwd,
            extra_env={
                "SLAPCRT_HOOK_EVENT": "PostToolUse",
                "SLAPCRT_TOOL_NAME": tool_name,
                "SLAPCRT_TOOL_INPUT": json.dumps(tool_input),
                "SLAPCRT_TOOL_IS_ERROR": "1" if is_error else "0",
                "SLAPCRT_TOOL_OUTPUT_PREVIEW": output[:1024],
            },
        )

    async def run_pre_compact(self, session_id: str, cwd: str) -> None:
        if not self._config.pre_compact_command:
            return
        await self._runner.run_shell(
            self._config.pre_compact_command,
            cwd=cwd,
            extra_env={
                "SLAPCRT_HOOK_EVENT": "PreCompact",
                "SLAPCRT_SESSION_ID": session_id,
            },
        )
