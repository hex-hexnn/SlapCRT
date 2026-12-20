"""Tests for sessions, JSONL+SQLite persistence, tools and the executor (`slapcrt.core` + `slapcrt.toolkit`)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from slapcrt.core import AgentLoop, EventLog, SessionController, SqliteSessionRepository
from slapcrt.providers import AbortSignal, MockProvider, ModelPricing, TextBlock, ToolUseBlock
from slapcrt.toolkit import (
    Tool,
    ToolCallRequest,
    ToolContext,
    ToolExecutionOutput,
    ToolExecutor,
    create_builtin_tools,
)


def test_session_state_transitions_and_followup_reopen() -> None:
    session = SessionController()
    assert session.state == "IDLE"
    with pytest.raises(ValueError, match="Illegal session state transition"):
        session.transition("COMPLETED")

    session.transition("RUNNING")
    session.transition("COMPLETED")
    assert session.is_terminal is False

    # Continuing the conversation after COMPLETED is allowed
    session.transition("RUNNING")
    session.transition("HALTED")
    assert session.is_terminal is True
    with pytest.raises(ValueError, match="Illegal session state transition"):
        session.transition("RUNNING")


@pytest.mark.asyncio
async def test_multiturn_loop_and_jsonl_sqlite_persistence(tmp_path: Path) -> None:
    event_log = EventLog(tmp_path / "events")
    repo = SqliteSessionRepository(tmp_path / "slapcrt.sqlite")
    try:
        session = SessionController(
            session_id="sess_py1",
            title="Hello test",
            cwd=str(tmp_path),
            event_log=event_log,
            repository=repo,
        )
        mock = MockProvider(script=[[TextBlock(text="Bug fixed cleanly.")]])
        loop = AgentLoop(
            session=session,
            provider=mock,
            default_model="gpt-4o-mini",
            default_pricing=ModelPricing(0.15, 0.6),
        )
        outcome = await loop.run("Fix typo")
        assert outcome.state == "COMPLETED"
        assert outcome.final_text == "Bug fixed cleanly."

        # Second message in the same conversation
        mock.enqueue([TextBlock(text="Follow-up answered.")])
        follow = await loop.run("And what else?")
        assert follow.state == "COMPLETED"
        assert follow.turns == 2

        turns = repo.get_turns("sess_py1")
        assert len(turns) == 2
        assert len(event_log.replay("sess_py1")) == 8
    finally:
        repo.close()


@pytest.mark.asyncio
async def test_react_tool_cycle_and_builtin_tools(tmp_path: Path) -> None:
    executor = ToolExecutor(cwd=str(tmp_path), tools=create_builtin_tools())
    sig = AbortSignal()

    # 1. Write a 25-line file
    initial = "\n".join(f"line_{i} = {i}" for i in range(25))
    w_res = await executor.execute_calls(
        [
            ToolCallRequest(
                id="c1", name="write_file", input={"path": "src/demo.py", "content": initial}
            )
        ],
        sig,
    )
    assert w_res[0].is_error is False

    # 2. Rejection of a lazy overwrite "..."
    lazy_res = await executor.execute_calls(
        [
            ToolCallRequest(
                id="c2", name="write_file", input={"path": "src/demo.py", "content": "..."}
            )
        ],
        sig,
    )
    assert lazy_res[0].is_error is True
    assert "Refusing destructive lazy overwrite" in lazy_res[0].output

    # 3. Edit + parallel read and grep
    e_res = await executor.execute_calls(
        [
            ToolCallRequest(
                id="c3",
                name="edit_file",
                input={"path": "src/demo.py", "oldText": "line_2 = 2", "newText": "line_2 = 42"},
            )
        ],
        sig,
    )
    assert e_res[0].is_error is False

    rg_res = await executor.execute_calls(
        [
            ToolCallRequest(
                id="c4",
                name="read_file",
                input={"path": "src/demo.py", "startLine": 2, "endLine": 4},
            ),
            ToolCallRequest(id="c5", name="grep", input={"pattern": "line_2 = 42"}),
        ],
        sig,
    )
    assert "line_2 = 42" in rg_res[0].output
    assert "src/demo.py:3: line_2 = 42" in rg_res[1].output

    # 4. Attempting to escape the working directory triggers halt_trigger
    esc_res = await executor.execute_calls(
        [ToolCallRequest(id="c6", name="read_file", input={"path": "../secret.txt"})],
        sig,
    )
    assert esc_res[0].is_error is True
    assert esc_res[0].halt_trigger is not None
    assert esc_res[0].halt_trigger.reason == "dangerous_command"

    # 5. Running a command via bash
    py_cmd = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
    b_res = await executor.execute_calls(
        [
            ToolCallRequest(
                id="b1",
                name="bash",
                input={"command": f'{py_cmd} -c "print(21 * 2)"'},
            )
        ],
        sig,
    )
    assert b_res[0].is_error is False
    assert "42" in b_res[0].output

    # 6. Full ReAct cycle in AgentLoop
    session = SessionController(session_id="sess_react", cwd=str(tmp_path))
    mock = MockProvider(
        script=[
            [
                ToolUseBlock(
                    id="r1",
                    name="read_file",
                    input={"path": "src/demo.py", "startLine": 3, "endLine": 3},
                )
            ],
            [TextBlock(text="Line 3 is line_2 = 42")],
        ]
    )
    loop = AgentLoop(session=session, provider=mock, tool_runner=executor)
    out = await loop.run("Check line 3")
    assert out.state == "COMPLETED"
    assert out.final_text == "Line 3 is line_2 = 42"


@pytest.mark.asyncio
async def test_parallel_reads_and_sibling_abort(tmp_path: Path) -> None:
    events: list[str] = []

    class _IdInput(BaseModel):
        id: str

    async def _slow_read(inp: _IdInput, _ctx: ToolContext) -> ToolExecutionOutput:
        events.append(f"start:{inp.id}")
        await asyncio.sleep(0.04)
        events.append(f"end:{inp.id}")
        return ToolExecutionOutput(output=inp.id)

    async def _fail_mut(inp: _IdInput, _ctx: ToolContext) -> ToolExecutionOutput:
        events.append(f"mutate:{inp.id}")
        return ToolExecutionOutput(output="boom", is_error=True)

    executor = ToolExecutor(
        cwd=str(tmp_path),
        tools=[
            Tool("slow_read", "read", _IdInput, lambda _i: True, _slow_read),
            Tool("fail_mut", "mut", _IdInput, lambda _i: False, _fail_mut),
        ],
        abort_siblings_on_error=True,
    )

    res = await executor.execute_calls(
        [
            ToolCallRequest("1", "slow_read", {"id": "r1"}),
            ToolCallRequest("2", "slow_read", {"id": "r2"}),
            ToolCallRequest("3", "fail_mut", {"id": "m1"}),
            ToolCallRequest("4", "slow_read", {"id": "r3_skipped"}),
        ],
        AbortSignal(),
    )

    assert sorted(events[:2]) == ["start:r1", "start:r2"]
    assert events[4] == "mutate:m1"
    assert "start:r3_skipped" not in events
    assert "Aborted because sibling tool" in res[3].output
