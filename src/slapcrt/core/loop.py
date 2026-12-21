"""
Module `slapcrt.core.loop` — a single, readable ReAct agent loop (`AgentLoop`).

Design principle #1: "One loop, zero magic".
Instead of hiding control flow in many layers of abstraction graphs, the entire lifecycle of an
agent step fits in a single `run(task)` method with a crystal-clear order of operations:

1. Check `maxTurns` and `BudgetGuard.check_before_turn()` -> if exceeded, trigger the `Circuit Breaker` (`HALTED`).
2. Pick the model and parameters via `ModelRouter.select()` (depending on The Slap escalation level L0..L3).
3. Prepare context and memory via `ContextManager.prepare_messages()`.
4. Stream the response from `ModelProvider.stream()`, forwarding text deltas live to the UI (`on_text_delta`).
5. Record the turn cost in SQLite + JSONL and check `BudgetGuard.check_after_turn()`.
6. **Branch A (the model invoked `tool_use` tools):**
   - Check loop detection (`check_tool_loop`),
   - Run the tools via `ToolExecutor` (if `critical_deny` fired -> trigger the `Circuit Breaker`!),
   - Verify the real state of the disk via `ValidationGate.post_tools()` (Gates):
     * On `FAIL` -> report the failure to `EscalationEngine` (The Slap +1 level!) and continue the loop,
     * On `PASS` -> reset the ladder back to the cheap model (`on_success`) and continue the loop.
7. **Branch B (the model returned a final answer without tools):**
   - Run `ValidationGate.completion_gate()` (background tests, required files, JSON schema):
     * On `FAIL` -> the model reported success prematurely! The Slap escalates the level, injects the error and continues the loop!
     * On `PASS` -> move to the `COMPLETED` state and return an `AgentRunOutcome` report.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from ..providers.registry import calculate_cost_usd
from ..providers.types import (
    ChatMessage,
    ChatRequest,
    ContentPart,
    ModelPricing,
    ModelProvider,
    TextBlock,
    TextPart,
    ToolUseBlock,
    ToolUsePart,
    UsageBlock,
)
from ..toolkit.executor import ToolCallRequest, ToolExecutor
from .budget import BudgetGuard
from .context import ContextManager
from .escalation import EscalationEngine
from .events import HaltReason, SessionState
from .persistence import EscalationRecord
from .router import ModelRouter, RoutedModelSelection
from .session import SessionController, SessionUsageTotals
from .validation import ValidationGate


@dataclass(slots=True)
class AgentRunOutcome:
    """Final result of running a task through `AgentLoop`."""

    state: SessionState
    final_text: str
    turns: int
    usage: SessionUsageTotals
    halt_reason: HaltReason | None = None


class AgentLoop:
    """Single ReAct loop tying together the model, tools, The Slap, Gates and Circuit Breaker."""

    def __init__(
        self,
        session: SessionController,
        provider: ModelProvider | None = None,
        default_model: str = "mock-default",
        default_pricing: ModelPricing | None = None,
        router: ModelRouter | None = None,
        tool_runner: ToolExecutor | None = None,
        validation_gate: ValidationGate | None = None,
        escalation: EscalationEngine | None = None,
        budget_guard: BudgetGuard | None = None,
        context_manager: ContextManager | None = None,
        system_prompt: str | None = None,
        max_turns: int = 25,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> None:
        if provider is None and router is None:
            raise ValueError("AgentLoop wymaga podania `provider` albo `router`")
        self._session = session
        self._provider = provider
        self._default_model = default_model
        self._default_pricing = default_pricing
        self._router = router
        self._tool_runner = tool_runner
        self._validation_gate = validation_gate
        self._escalation = escalation
        self._budget_guard = budget_guard
        self._context_manager = context_manager
        self._system_prompt = system_prompt
        self._max_turns = max_turns
        self._on_text_delta = on_text_delta

    async def run(self, task: str) -> AgentRunOutcome:
        session = self._session

        if session.state in ("IDLE", "COMPLETED"):
            session.transition("RUNNING")

        session.messages.append(ChatMessage(role="user", content=task))
        session.emit({"type": "user_message", "turn": session.usage.turns + 1, "text": task})

        final_text = ""
        turns_this_run = 0
        used_tools_in_run = False

        try:
            while not session.is_terminal:
                next_turn = session.usage.turns + 1
                turns_this_run += 1

                if turns_this_run > self._max_turns:
                    await session.halt(
                        "max_turns_exceeded", f"Reached maxTurns ({self._max_turns})"
                    )
                    break

                if self._budget_guard is not None:
                    pre = self._budget_guard.check_before_turn(next_turn, session.usage)
                    if not pre.ok:
                        await session.halt(pre.reason or "budget_exceeded", pre.details)
                        break

                selection = self._select_model(next_turn, session.escalation_level)
                sys_parts = [
                    s
                    for s in (self._system_prompt, selection.system_append)
                    if s and s.strip()
                ]
                combined_system = "\n\n".join(sys_parts) if sys_parts else None

                tool_specs = self._tool_runner.get_tool_specs() if self._tool_runner else []

                if self._context_manager is not None:
                    prep_messages, prep_system, compact_stats = (
                        await self._context_manager.prepare_messages_async(
                            session.messages,
                            combined_system,
                            tool_specs=tool_specs,
                        )
                    )
                    if compact_stats is not None:
                        before_tok, after_tok = compact_stats
                        session.messages = list(prep_messages)
                        session.emit(
                            {
                                "type": "context_compacted",
                                "turn": next_turn,
                                "tokensBefore": before_tok,
                                "tokensAfter": after_tok,
                                "savedTokens": max(0, before_tok - after_tok),
                            }
                        )
                else:
                    prep_messages, prep_system = session.messages, combined_system

                req = ChatRequest(
                    model=selection.model,
                    messages=prep_messages,
                    system=prep_system,
                    tools=tool_specs,
                    temperature=selection.temperature,
                    reasoning_effort=selection.reasoning_effort,
                )

                turn_text = ""
                tool_calls: list[ToolCallRequest] = []
                tokens_in = 0
                tokens_out = 0
                cache_read: int | None = None

                turn_started = time.perf_counter()
                async for block in selection.provider.stream(req, session.signal):
                    if isinstance(block, TextBlock):
                        turn_text += block.text
                        if self._on_text_delta is not None:
                            self._on_text_delta(block.text)
                    elif isinstance(block, ToolUseBlock):
                        tool_calls.append(
                            ToolCallRequest(id=block.id, name=block.name, input=block.input)
                        )
                    elif isinstance(block, UsageBlock):
                        tokens_in += block.input_tokens
                        tokens_out += block.output_tokens
                        if block.cache_read_tokens is not None:
                            cache_read = (cache_read or 0) + block.cache_read_tokens

                turn_latency_ms = round((time.perf_counter() - turn_started) * 1000)
                cost_usd = calculate_cost_usd(
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    pricing=selection.pricing,
                    cache_read_tokens=cache_read,
                )

                session.record_turn_usage(
                    seq=next_turn,
                    model=selection.model,
                    provider_id=selection.provider.id,
                    text=turn_text,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    cache_read_tokens=cache_read,
                    latency_ms=turn_latency_ms,
                )

                if tool_calls:
                    parts: list[ContentPart] = []
                    if turn_text:
                        parts.append(TextPart(text=turn_text))
                    for tc in tool_calls:
                        parts.append(ToolUsePart(id=tc.id, name=tc.name, input=tc.input))
                    session.messages.append(ChatMessage(role="assistant", content=parts))
                else:
                    session.messages.append(ChatMessage(role="assistant", content=turn_text))

                if self._budget_guard is not None:
                    post = self._budget_guard.check_after_turn(next_turn, session.usage)
                    if not post.ok:
                        await session.halt(post.reason or "budget_exceeded", post.details)
                        break

                # Branch A: the model requested tool execution (`tool_calls`)
                if tool_calls:
                    used_tools_in_run = True
                    if self._budget_guard is not None:
                        loop_verdict = self._budget_guard.check_tool_loop(tool_calls)
                        if not loop_verdict.ok:
                            await session.halt(
                                loop_verdict.reason or "loop_detected", loop_verdict.details
                            )
                            break

                    for tc in tool_calls:
                        session.emit(
                            {
                                "type": "tool_use",
                                "turn": next_turn,
                                "toolCallId": tc.id,
                                "tool": tc.name,
                                "input": tc.input,
                            }
                        )

                    if self._tool_runner is None:
                        for tc in tool_calls:
                            err_msg = (
                                f'Tool "{tc.name}" is unavailable (no ToolExecutor configured).'
                            )
                            session.messages.append(
                                ChatMessage(
                                    role="tool",
                                    content=err_msg,
                                    tool_call_id=tc.id,
                                    tool_name=tc.name,
                                    is_error=True,
                                )
                            )
                            session.emit(
                                {
                                    "type": "tool_result",
                                    "turn": next_turn,
                                    "toolCallId": tc.id,
                                    "tool": tc.name,
                                    "output": err_msg,
                                    "isError": True,
                                    "durationMs": 0,
                                }
                            )
                        continue

                    results = await self._tool_runner.execute_calls(tool_calls, session.signal)

                    triggered_halt = False
                    for res in results:
                        session.emit(
                            {
                                "type": "tool_result",
                                "turn": next_turn,
                                "toolCallId": res.tool_call_id,
                                "tool": res.tool_name,
                                "output": res.output,
                                "isError": res.is_error,
                                "durationMs": res.duration_ms,
                            }
                        )
                        session.messages.append(
                            ChatMessage(
                                role="tool",
                                content=res.output,
                                tool_call_id=res.tool_call_id,
                                tool_name=res.tool_name,
                                is_error=res.is_error,
                            )
                        )
                        if res.halt_trigger is not None:
                            await session.halt(
                                res.halt_trigger.reason, res.halt_trigger.details
                            )
                            triggered_halt = True
                            break

                    if triggered_halt or session.is_terminal:
                        break

                    if self._budget_guard is not None:
                        out_loop = self._budget_guard.check_tool_loop(tool_calls, results)
                        if not out_loop.ok:
                            await session.halt(
                                out_loop.reason or "loop_detected", out_loop.details
                            )
                            break

                    if self._validation_gate is not None:
                        session.transition("VALIDATING")
                        verdict = await self._validation_gate.post_tools(tool_calls, results)
                        session.emit(
                            {
                                "type": "validation",
                                "turn": next_turn,
                                "gate": verdict.gate,
                                "verdict": "pass" if verdict.passed else "fail",
                                "details": verdict.details,
                            }
                        )
                        if not verdict.passed:
                            cont = await self._handle_gate_failure(
                                next_turn,
                                selection.model,
                                verdict.details or "post_tool validation failed",
                                made_progress=verdict.made_progress,
                            )
                            if not cont:
                                break
                            continue

                        self._handle_gate_success()
                        session.transition("RUNNING")
                    else:
                        any_err = any(r.is_error for r in results)
                        if any_err and self._escalation is not None:
                            first_err = next(r for r in results if r.is_error)
                            session.transition("VALIDATING")
                            cont = await self._handle_gate_failure(
                                next_turn, selection.model, first_err.output
                            )
                            if not cont:
                                break
                            continue
                        if not any_err:
                            self._handle_gate_success()

                    continue

                # Branch B: no tool calls -> final gate `completion_gate`
                # We run it only when the agent used tools in this task OR explicit rules are configured
                # (tests, JSON, required files), to avoid cluttering simple chats like "hello".
                final_text = turn_text
                if self._validation_gate is not None:
                    rules = self._validation_gate.get_rules()
                    has_active_rules = bool(
                        rules.completion_test_command
                        or rules.require_json_output
                        or rules.required_files
                        or session.plan
                    )
                    if used_tools_in_run or has_active_rules:
                        session.transition("VALIDATING")
                        verdict = await self._validation_gate.completion_gate(
                            final_text, plan_steps=session.plan
                        )
                        session.emit(
                            {
                                "type": "validation",
                                "turn": next_turn,
                                "gate": verdict.gate,
                                "verdict": "pass" if verdict.passed else "fail",
                                "details": verdict.details,
                            }
                        )
                        if not verdict.passed:
                            cont = await self._handle_gate_failure(
                                next_turn,
                                selection.model,
                                verdict.details or "Completion gate failed",
                                inject_user_feedback=True,
                                made_progress=verdict.made_progress,
                            )
                            if not cont:
                                break
                            continue

                        self._handle_gate_success()

                session.transition("COMPLETED")
                break

        except InterruptedError:
            if not session.is_terminal:
                await session.halt(session.halt_reason or "user_abort")
        except Exception:
            if not session.is_terminal:
                if session.signal.aborted:
                    await session.halt(session.halt_reason or "user_abort")
                else:
                    session.transition("FAILED")
                    raise
            if not session.signal.aborted:
                raise

        return AgentRunOutcome(
            state=session.state,
            final_text=final_text,
            turns=session.usage.turns,
            usage=SessionUsageTotals(
                turns=session.usage.turns,
                tokens_in=session.usage.tokens_in,
                tokens_out=session.usage.tokens_out,
                cost_usd=session.usage.cost_usd,
            ),
            halt_reason=session.halt_reason,
        )

    def _select_model(self, turn: int, escalation_level: int) -> RoutedModelSelection:
        if self._router is not None:
            return self._router.select(turn, escalation_level)
        assert self._provider is not None
        return RoutedModelSelection(
            provider=self._provider,
            model=self._default_model,
            pricing=self._default_pricing,
        )

    def _handle_gate_success(self) -> None:
        if self._escalation is not None and self._escalation.level > 0:
            self._escalation.on_success()
            self._session.set_escalation_level(self._escalation.level)

    async def _handle_gate_failure(
        self,
        turn: int,
        current_model: str,
        trigger: str,
        inject_user_feedback: bool = False,
        made_progress: bool = False,
    ) -> bool:
        session = self._session
        if self._escalation is None:
            if inject_user_feedback:
                session.messages.append(
                    ChatMessage(
                        role="user",
                        content=f"[VALIDATION FAILED] {trigger}. Fix the issue before completing the task.",
                    )
                )
            session.transition("RUNNING")
            return True

        if made_progress:
            decision = self._escalation.on_partial_progress(
                turn=turn, current_model=current_model, trigger=trigger
            )
            if decision.feedback_message:
                session.messages.append(
                    ChatMessage(role="user", content=decision.feedback_message)
                )
            session.transition("RUNNING")
            return True

        session.transition("ESCALATING")
        decision = self._escalation.on_failure(
            turn=turn, current_model=current_model, trigger=trigger
        )
        session.set_escalation_level(decision.next_level)

        if session.repository is not None:
            session.repository.record_escalation(
                EscalationRecord(
                    session_id=session.id,
                    turn=turn,
                    level=decision.next_level,
                    from_model=decision.from_model,
                    to_model=decision.to_model,
                    trigger=decision.trigger,
                    created_at=int(time.time() * 1000),
                )
            )

        session.emit(
            {
                "type": "escalation",
                "turn": turn,
                "level": decision.next_level,
                "from": decision.from_model,
                "to": decision.to_model,
                "trigger": decision.trigger,
            }
        )

        if decision.action == "halt":
            await session.halt("ladder_exhausted", decision.trigger)
            return False

        if inject_user_feedback or decision.feedback_message:
            feedback = decision.feedback_message or (
                f"[SLAP ESCALATION L{decision.next_level}] Validation failed: {trigger}. "
                "Fix the underlying cause immediately."
            )
            session.messages.append(ChatMessage(role="user", content=feedback))

        session.transition("RUNNING")
        return True
