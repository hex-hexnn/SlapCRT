"""Tests for Context Engineering v2: hybrid compaction, deferred tool schemas + search_tools, and /context."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from slapcrt.core import (
    AgentLoop,
    BudgetLimits,
    ContextManager,
    EscalationEngine,
    GateRulesConfig,
    LadderPolicy,
    MemoryStore,
    ModelRouter,
    SessionController,
    ValidationGate,
    create_memory_tools,
)
from slapcrt.providers import (
    AbortSignal,
    ChatMessage,
    MockProvider,
    ModelSpec,
    ProviderRegistry,
    TextBlock,
    ToolUsePart,
)
from slapcrt.toolkit import (
    BackgroundProcessManager,
    ToolCallRequest,
    ToolExecutor,
    create_background_tools,
    create_builtin_tools,
    create_search_tools_tool,
)
from slapcrt.tui import HarnessClient, handle_slash_command


@pytest.mark.asyncio
async def test_hybrid_compaction_structured_semantic_and_event_emission(tmp_path: Path) -> None:
    cm = ContextManager(compaction_threshold_tokens=40, keep_recent_messages=3)
    history = [
        ChatMessage(role="user", content="INITIAL TASK: fix auth middleware"),
        ChatMessage(
            role="assistant",
            content=[ToolUsePart(id="c1", name="edit_file", input={"path": "src/auth.py"})],
        ),
        ChatMessage(
            role="tool",
            content="Edited src/auth.py (1 replacement).",
            tool_call_id="c1",
            tool_name="edit_file",
        ),
        ChatMessage(
            role="assistant",
            content=[ToolUsePart(id="c2", name="test_runner", input={})],
        ),
        ChatMessage(
            role="tool",
            content="FAILED tests/test_auth.py::test_token_expiry " + ("x" * 800),
            tool_call_id="c2",
            tool_name="test_runner",
            is_error=True,
        ),
        ChatMessage(role="assistant", content="Investigating token expiry."),
        ChatMessage(role="user", content="Please finish up."),
        ChatMessage(role="assistant", content="Almost ready."),
    ]

    # 1. Structured zero-cost compaction
    compacted, before_t, after_t = await cm.compact_async(history)
    assert before_t > after_t
    assert compacted[0].content == "INITIAL TASK: fix auth middleware"
    summary = str(compacted[1].content)
    assert "Modified files: src/auth.py" in summary
    assert "Errors / Failed checks:" in summary
    assert "test_token_expiry" in summary
    assert compacted[2].role != "tool"

    # 2. Semantic compaction via cheap MockProvider
    summarizer = MockProvider("sum", script=[[TextBlock("- Fixed src/auth.py, token test failing")]])
    compacted_sem, _, _ = await cm.compact_async(
        history, summarizer_provider=summarizer, summarizer_model="cheap-sum"
    )
    assert "[COMPACTED SESSION HISTORY — semantic summary]" in str(compacted_sem[1].content)
    assert "Fixed src/auth.py" in str(compacted_sem[1].content)

    # 3. AgentLoop emits `context_compacted` event to EventLog
    session = SessionController("sess_cmp", cwd=str(tmp_path))
    session.messages = list(history)
    loop = AgentLoop(
        session=session,
        provider=MockProvider("m", script=[[TextBlock("Done after compaction.")]]),
        context_manager=ContextManager(compaction_threshold_tokens=40, keep_recent_messages=3),
    )
    out = await loop.run("Wrap up")
    assert out.state == "COMPLETED"
    cmp_events = [
        e for e in session.event_log.replay("sess_cmp") if e.get("type") == "context_compacted"
    ]
    assert len(cmp_events) == 1
    assert cmp_events[0]["savedTokens"] > 0


@pytest.mark.asyncio
async def test_deferred_tools_and_search_tools_unlock(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "memory")
    bg = BackgroundProcessManager()
    executor = ToolExecutor(
        cwd=str(tmp_path),
        tools=[
            *create_builtin_tools(),
            *create_background_tools(bg),
            *create_memory_tools(mem),
        ],
        defer_secondary_tools=True,
    )
    executor.register(create_search_tools_tool(executor))

    initial_names = [s.name for s in executor.get_tool_specs()]
    assert "read_file" in initial_names
    assert "search_tools" in initial_names
    assert "bg_start" not in initial_names
    assert "memory_read_topic" not in initial_names

    # Invoke `search_tools` for background processes -> unlocks bg_* on subsequent turns
    res = await executor.execute_calls(
        [ToolCallRequest("s1", "search_tools", {"query": "background"})],
        AbortSignal(),
    )
    assert res[0].is_error is False
    assert "bg_start" in res[0].output

    after_names = [s.name for s in executor.get_tool_specs()]
    assert "bg_start" in after_names
    assert "bg_logs" in after_names
    assert "bg_stop" in after_names
    assert "memory_read_topic" not in after_names


@pytest.mark.asyncio
async def test_slash_context_breakdown_and_manual_compact(tmp_path: Path) -> None:
    reg = ProviderRegistry()
    reg.register(MockProvider("m"))
    sess = SessionController("sess_ctx_cmd", cwd=str(tmp_path))
    esc = EscalationEngine(LadderPolicy(ModelSpec("m", "c"), ModelSpec("m", "f")))
    executor = ToolExecutor(cwd=str(tmp_path), tools=create_builtin_tools())
    cm = ContextManager(compaction_threshold_tokens=5000, keep_recent_messages=2)

    client = HarnessClient(
        session=sess,
        escalation=esc,
        router=ModelRouter(reg, esc),
        validation_gate=ValidationGate(GateRulesConfig(cwd=str(tmp_path))),
        budget_limits=BudgetLimits(),
        run_task=lambda _p, _d: asyncio.sleep(0),  # type: ignore[arg-type, return-value]
        context_manager=cm,
        tool_executor=executor,
        system_prompt="You are SlapCRT.",
    )

    await handle_slash_command("/context", client)
    last_entry = client.get_snapshot().feed[-1]
    assert "Context Window Budget" in last_entry.title
    assert "Tool Schemas" in last_entry.body
    assert "Message History" in last_entry.body

    await handle_slash_command("/context compact", client)
    assert "Context Compaction" in client.get_snapshot().feed[-1].title
