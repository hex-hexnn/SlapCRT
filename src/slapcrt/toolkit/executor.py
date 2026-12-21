"""
Module `slapcrt.toolkit.executor` — concurrent tool executor `ToolExecutor`.

How does concurrency partitioning (`_partition_concurrency`) work?
When the model requests in a single turn, for example:
    1. `read_file("a.py")`   (concurrency-safe)
    2. `grep("TODO")`        (concurrency-safe)
    3. `edit_file("a.py")`   (MUTATION — requires exclusive execution!)
    4. `read_file("b.py")`   (concurrency-safe)

`ToolExecutor` groups calls 1 and 2 into a single parallel batch (`asyncio.gather`),
waits for it to finish, runs mutation 3 sequentially, and if mutation 3 fails while
`abort_siblings_on_error=True`, automatically cancels step 4 so the agent never
operates on an inconsistent file state!
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from ..providers.types import AbortSignal, ToolSpec
from .hooks import ShellHooksRunner
from .policy import PolicyEngine
from .sandbox import SandboxViolationError
from .tool import Tool, ToolContext, pydantic_to_json_schema


@dataclass(slots=True)
class ToolCallRequest:
    """Single tool invocation requested by `AgentLoop`."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass(slots=True)
class HaltTriggerInfo:
    """Signal to `AgentLoop` that a tool violated a critical guardrail and the Circuit Breaker (`HALTED`) must trip."""

    reason: Literal["dangerous_command", "permission_denied"]
    details: str


@dataclass(slots=True)
class ToolCallResult:
    """Complete result of a single tool invocation returned to `AgentLoop`."""

    tool_call_id: str
    tool_name: str
    output: str
    is_error: bool
    duration_ms: int
    halt_trigger: HaltTriggerInfo | None = None


PermissionPrompter = Callable[[str, dict[str, Any], str | None], Awaitable[bool]]


class ToolExecutor:
    """Registry and safe executor for built-in, memory, skill, and MCP tools."""

    def __init__(
        self,
        cwd: str,
        tools: list[Tool[Any]] | None = None,
        policy: PolicyEngine | None = None,
        hooks: ShellHooksRunner | None = None,
        on_ask_permission: PermissionPrompter | None = None,
        abort_siblings_on_error: bool = True,
        defer_secondary_tools: bool = False,
    ) -> None:
        self._cwd = cwd
        self._policy = policy
        self._hooks = hooks
        self._on_ask_permission = on_ask_permission
        self._abort_siblings_on_error = abort_siblings_on_error
        self._defer_secondary_tools = defer_secondary_tools
        self._tools: dict[str, Tool[Any]] = {}
        self._unlocked_tools: set[str] = set()

        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool[Any]) -> None:
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def unlock_tool(self, name: str) -> bool:
        if name in self._tools:
            self._unlocked_tools.add(name)
            return True
        return False

    def get_unlocked_tools(self) -> list[str]:
        return sorted(self._unlocked_tools)

    def get_deferred_catalog(self) -> list[tuple[str, str]]:
        """Returns `(name, category)` for currently deferred tools not yet unlocked."""
        if not self._defer_secondary_tools:
            return []
        out: list[tuple[str, str]] = []
        for tool in self._tools.values():
            if not tool.deferred or tool.name in self._unlocked_tools:
                continue
            if self._policy and not self._policy.is_tool_allowed_in_prompt(tool.name):
                continue
            out.append((tool.name, tool.category))
        return sorted(out)

    def search_tools(self, query: str) -> list[Tool[Any]]:
        """Finds deferred tools matching `query`, unlocks them for subsequent turns, and returns them."""
        terms = [t for t in query.lower().split() if t]
        matches: list[Tool[Any]] = []
        for tool in self._tools.values():
            if self._policy and not self._policy.is_tool_allowed_in_prompt(tool.name):
                continue
            haystack = f"{tool.name} {tool.category} {tool.description}".lower()
            if not terms or any(term in haystack for term in terms):
                if tool.deferred:
                    self._unlocked_tools.add(tool.name)
                matches.append(tool)
        return matches

    def get_tool_specs(self) -> list[ToolSpec]:
        """Returns tool schemas in deterministic order, omitting locked deferred tools to save tokens."""
        specs: list[ToolSpec] = []
        # Stable ordering: core tools first, then unlocked deferred tools alphabetically (preserves prompt cache prefix)
        ordered = [t for t in self._tools.values() if not t.deferred] + sorted(
            (t for t in self._tools.values() if t.deferred and t.name in self._unlocked_tools),
            key=lambda t: t.name,
        )
        if not self._defer_secondary_tools:
            ordered = list(self._tools.values())

        for tool in ordered:
            if self._policy and not self._policy.is_tool_allowed_in_prompt(tool.name):
                continue
            schema = tool.input_json_schema or pydantic_to_json_schema(tool.schema)
            specs.append(
                ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    input_schema=schema,
                )
            )
        return specs

    async def execute_calls(
        self, calls: list[ToolCallRequest], parent_signal: AbortSignal
    ) -> list[ToolCallResult]:
        """Executes a batch of tool calls, partitioning into parallel reads and sequential mutations."""
        batches = self._partition_concurrency(calls)
        all_results: list[ToolCallResult] = []

        for batch_idx, (is_concurrent, items) in enumerate(batches):
            if parent_signal.aborted:
                break

            if is_concurrent and len(items) > 1:
                batch_signal = AbortSignal()

                def _forward_abort(sig: AbortSignal = batch_signal) -> None:
                    sig.abort(parent_signal.reason or "Parent aborted")

                parent_signal.add_listener(_forward_abort)

                async def _run_parallel_item(
                    call: ToolCallRequest, sig: AbortSignal = batch_signal
                ) -> ToolCallResult:
                    res = await self._execute_single(call, sig)
                    if res.halt_trigger or (res.is_error and self._abort_siblings_on_error):
                        sig.abort(f'Sibling tool "{call.name}" failed')
                    return res

                try:
                    results = await asyncio.gather(*(_run_parallel_item(c) for c in items))
                    all_results.extend(results)
                finally:
                    parent_signal.remove_listener(_forward_abort)
            else:
                for call in items:
                    res = await self._execute_single(call, parent_signal)
                    all_results.append(res)
                    if res.halt_trigger or (res.is_error and self._abort_siblings_on_error):
                        # Cancel remaining tools in subsequent batches (sibling abort)
                        for _, rem_items in batches[batch_idx + 1 :]:
                            for skipped in rem_items:
                                all_results.append(
                                    ToolCallResult(
                                        tool_call_id=skipped.id,
                                        tool_name=skipped.name,
                                        output=f'Aborted because sibling tool "{call.name}" failed.',
                                        is_error=True,
                                        duration_ms=0,
                                    )
                                )
                        return all_results

            if any(r.halt_trigger is not None for r in all_results):
                break

        return all_results

    def _partition_concurrency(
        self, calls: list[ToolCallRequest]
    ) -> list[tuple[bool, list[ToolCallRequest]]]:
        batches: list[tuple[bool, list[ToolCallRequest]]] = []
        for call in calls:
            tool = self._tools.get(call.name)
            safe = False
            if tool is not None:
                try:
                    parsed = tool.schema.model_validate(call.input)
                    safe = bool(tool.is_concurrency_safe(parsed))
                except ValidationError:
                    safe = False

            if safe and batches and batches[-1][0]:
                batches[-1][1].append(call)
            else:
                batches.append((safe, [call]))
        return batches

    async def _execute_single(
        self, call: ToolCallRequest, signal: AbortSignal
    ) -> ToolCallResult:
        started = time.perf_counter()
        tool = self._tools.get(call.name)

        def _elapsed_ms() -> int:
            return round((time.perf_counter() - started) * 1000)

        if tool is None:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output=f'Unknown tool "{call.name}"',
                is_error=True,
                duration_ms=_elapsed_ms(),
            )

        # Step 1: Deterministic `PolicyEngine` check BEFORE executing tool code
        if self._policy is not None:
            verdict = self._policy.evaluate(call.name, call.input, self._cwd)
            if verdict.decision == "critical_deny":
                reason = verdict.reason or "Dangerous operation blocked"
                return ToolCallResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    output=f"CRITICAL DENY: {reason}",
                    is_error=True,
                    duration_ms=_elapsed_ms(),
                    halt_trigger=HaltTriggerInfo(reason="dangerous_command", details=reason),
                )
            if verdict.decision == "deny":
                return ToolCallResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    output=f'Policy denied "{call.name}": {verdict.reason or "Not allowed"}',
                    is_error=True,
                    duration_ms=_elapsed_ms(),
                )
            if verdict.decision == "ask":
                if self._on_ask_permission is None:
                    return ToolCallResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        output=f'Action "{call.name}" requires user approval ({verdict.reason or "ask policy"}), but no approval handler is attached.',
                        is_error=True,
                        duration_ms=_elapsed_ms(),
                    )
                approved = await self._on_ask_permission(call.name, call.input, verdict.reason)
                if not approved:
                    return ToolCallResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        output=f'User rejected "{call.name}".',
                        is_error=True,
                        duration_ms=_elapsed_ms(),
                        halt_trigger=HaltTriggerInfo(
                            reason="permission_denied",
                            details=f"User rejected {call.name}",
                        ),
                    )

        # Step 2: Validate tool arguments with Pydantic
        try:
            parsed_input = tool.schema.model_validate(call.input)
        except ValidationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output=f'Invalid arguments for "{call.name}": {exc}',
                is_error=True,
                duration_ms=_elapsed_ms(),
            )

        if signal.aborted:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output="Aborted by sibling failure or session circuit breaker.",
                is_error=True,
                duration_ms=_elapsed_ms(),
            )

        # Step 3: Optional deterministic `PreToolUse` shell hook
        if self._hooks is not None:
            blocked, msg = await self._hooks.run_pre_tool_use(call.name, call.input, self._cwd)
            if blocked:
                return ToolCallResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    output=f"Blocked by PreToolUse hook: {msg or 'non-zero exit'}",
                    is_error=True,
                    duration_ms=_elapsed_ms(),
                )

        # Step 4: Actual tool execution
        try:
            out = await tool.execute(parsed_input, ToolContext(cwd=self._cwd, signal=signal))
            if self._hooks is not None:
                await self._hooks.run_post_tool_use(
                    call.name, call.input, out.output, out.is_error, self._cwd
                )
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output=out.output,
                is_error=out.is_error,
                duration_ms=_elapsed_ms(),
            )
        except SandboxViolationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output=str(exc),
                is_error=True,
                duration_ms=_elapsed_ms(),
                halt_trigger=(
                    HaltTriggerInfo(reason="dangerous_command", details=str(exc))
                    if exc.critical
                    else None
                ),
            )
        except InterruptedError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output=f"Aborted: {exc}",
                is_error=True,
                duration_ms=_elapsed_ms(),
            )
        except Exception as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                output=f"Tool error: {exc}",
                is_error=True,
                duration_ms=_elapsed_ms(),
            )


class SearchToolsInput(BaseModel):
    query: str = Field(
        description="Keyword or capability to search (e.g. 'background', 'memory', 'skill', 'github')"
    )


def create_search_tools_tool(executor: ToolExecutor) -> Tool[Any]:
    """Creates a lightweight `search_tools` tool that unlocks deferred tools on demand."""
    from .tool import ToolExecutionOutput

    async def _execute(inp: SearchToolsInput, _ctx: ToolContext) -> ToolExecutionOutput:
        found = executor.search_tools(inp.query)
        if not found:
            catalog = executor.get_deferred_catalog()
            avail = ", ".join(f"{name} ({cat})" for name, cat in catalog) or "(none)"
            return ToolExecutionOutput(
                output=f'No tools matched "{inp.query}". Deferred tools available: {avail}'
            )
        lines = [f'Unlocked/matched {len(found)} tool(s) for "{inp.query}":']
        for t in found:
            tag = " [unlocked]" if t.deferred else " [core]"
            lines.append(f"- {t.name}{tag}: {t.description}")
        return ToolExecutionOutput(output="\n".join(lines))

    return Tool(
        name="search_tools",
        description=(
            "Search and unlock deferred tools (background processes, persistent memory, skills, MCP integrations) "
            "so their full schemas become available on the next turn."
        ),
        schema=SearchToolsInput,
        is_concurrency_safe=lambda _i: True,
        execute=_execute,
        deferred=False,
        category="core",
    )
