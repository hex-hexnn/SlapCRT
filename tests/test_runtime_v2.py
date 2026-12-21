"""Tests for Runtime v2 features: background processes, partial-progress delta feedback, explicit plans, and approval modes."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from slapcrt.core import (
    AgentLoop,
    BudgetLimits,
    EscalationEngine,
    GateRulesConfig,
    LadderPolicy,
    ModelRouter,
    SessionController,
    ValidationGate,
    create_plan_tool,
)
from slapcrt.providers import (
    AbortSignal,
    MockProvider,
    ModelSpec,
    ProviderRegistry,
    TextBlock,
    ToolUseBlock,
)
from slapcrt.toolkit import (
    BackgroundProcessManager,
    PolicyEngine,
    ToolCallRequest,
    ToolExecutor,
    create_background_tools,
    create_builtin_tools,
)
from slapcrt.tui import HarnessClient, handle_slash_command


@pytest.mark.asyncio
async def test_background_process_lifecycle_and_abort_cleanup(tmp_path: Path) -> None:
    mgr = BackgroundProcessManager(max_processes=2, max_log_lines=50)
    executor = ToolExecutor(cwd=str(tmp_path), tools=create_background_tools(mgr))
    sig = AbortSignal()

    py_cmd = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
    cmd = f'{py_cmd} -u -c "import time; print(\'SERVER_READY\'); time.sleep(10)"'

    start_res = await executor.execute_calls(
        [ToolCallRequest("bg1", "bg_start", {"command": cmd, "label": "dev-server"})],
        sig,
    )
    assert start_res[0].is_error is False
    assert "Started background process bg_" in start_res[0].output
    proc_id = mgr.list_processes()[0].id

    # Give the child process a brief moment to emit its first stdout line
    for _ in range(20):
        _, lines = mgr.get_logs(proc_id)
        if any("SERVER_READY" in line for line in lines):
            break
        await asyncio.sleep(0.1)

    logs_res = await executor.execute_calls(
        [ToolCallRequest("bg2", "bg_logs", {"procId": proc_id, "tailLines": 10})],
        sig,
    )
    assert logs_res[0].is_error is False
    assert "SERVER_READY" in logs_res[0].output

    stop_res = await executor.execute_calls(
        [ToolCallRequest("bg3", "bg_stop", {"procId": proc_id})],
        sig,
    )
    assert stop_res[0].is_error is False
    assert mgr.active_count() == 0

    # Verify AbortSignal automatically kills active background processes
    sig2 = AbortSignal()
    managed2 = await mgr.start(cmd, cwd=str(tmp_path), signal=sig2)
    assert managed2.is_running is True
    sig2.abort("ESC pressed")
    await asyncio.sleep(0.15)
    await mgr.stop_all()
    assert mgr.active_count() == 0


@pytest.mark.asyncio
async def test_partial_progress_holds_escalation_and_sends_delta_feedback(tmp_path: Path) -> None:
    # A small test script whose output progresses: 4/6 -> 5/6 -> 6/6 passed
    (tmp_path / "state.txt").write_text("0", encoding="utf-8")
    (tmp_path / "run_suite.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "stage = int(Path('state.txt').read_text())\n"
        "Path('state.txt').write_text(str(stage + 1))\n"
        "if stage == 0:\n"
        "    print('FAILED tests/test_a.py::test_one')\n"
        "    print('FAILED tests/test_a.py::test_two')\n"
        "    print('4 passed, 2 failed in 0.10s')\n"
        "    sys.exit(1)\n"
        "if stage == 1:\n"
        "    print('FAILED tests/test_a.py::test_two')\n"
        "    print('5 passed, 1 failed in 0.10s')\n"
        "    sys.exit(1)\n"
        "print('6 passed in 0.10s')\n",
        encoding="utf-8",
    )

    cheap_prov = MockProvider(
        "cheap",
        script=[
            [TextBlock("First attempt")],
            [TextBlock("Second attempt (fixed test_one)")],
            [TextBlock("Third attempt (fixed test_two)")],
        ],
    )
    frontier_prov = MockProvider("frontier", script=[[TextBlock("Should not be called")]])
    reg = ProviderRegistry()
    reg.register(cheap_prov)
    reg.register(frontier_prov)

    esc = EscalationEngine(
        LadderPolicy(
            cheap=ModelSpec("cheap", "cheap-m"),
            frontier=ModelSpec("frontier", "frontier-m"),
        )
    )
    router = ModelRouter(reg, esc)
    session = SessionController("sess_delta", cwd=str(tmp_path))
    py_cmd = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
    gate = ValidationGate(
        GateRulesConfig(cwd=str(tmp_path), completion_test_command=f"{py_cmd} run_suite.py")
    )

    outcome = await AgentLoop(
        session=session,
        router=router,
        escalation=esc,
        validation_gate=gate,
    ).run("Fix all 6 tests")

    assert outcome.state == "COMPLETED"
    # Turn 1 failed (4/6 -> L1). Turn 2 made progress (5/6 -> stayed on L1, never escalated to L2/L3!)
    assert len(frontier_prov.requests) == 0
    assert len(cheap_prov.requests) == 3
    # Confirm delta progress feedback was injected before Turn 3
    third_msgs = " ".join(str(m.content) for m in cheap_prov.requests[2].messages)
    assert "PROGRESS: 4/6 -> 5/6 passed" in third_msgs
    assert "tests/test_a.py::test_two" in third_msgs


@pytest.mark.asyncio
async def test_explicit_plan_blocks_premature_completion(tmp_path: Path) -> None:
    session = SessionController("sess_plan", cwd=str(tmp_path))
    executor = ToolExecutor(
        cwd=str(tmp_path),
        tools=[*create_builtin_tools(), create_plan_tool(session)],
    )
    mock = MockProvider(
        script=[
            # Turn 1: create a 2-step plan with step 2 still pending
            [
                ToolUseBlock(
                    "p1",
                    "update_plan",
                    {
                        "steps": [
                            {"title": "Read config", "status": "done"},
                            {"title": "Update parser", "status": "pending"},
                        ]
                    },
                )
            ],
            # Turn 2: prematurely try to finish while step 2 is pending -> blocked by completion_gate!
            [TextBlock("All done!")],
            # Turn 3: mark step 2 done
            [
                ToolUseBlock(
                    "p2",
                    "update_plan",
                    {
                        "steps": [
                            {"title": "Read config", "status": "done"},
                            {"title": "Update parser", "status": "done"},
                        ]
                    },
                )
            ],
            # Turn 4: finish cleanly
            [TextBlock("Plan completed.")],
        ]
    )
    gate = ValidationGate(GateRulesConfig(cwd=str(tmp_path)))
    outcome = await AgentLoop(
        session=session,
        provider=mock,
        validation_gate=gate,
        tool_runner=executor,
    ).run("Execute multi-step task")

    assert outcome.state == "COMPLETED"
    assert outcome.turns == 4
    plan_events = [e for e in session.event_log.replay("sess_plan") if e.get("type") == "plan_update"]
    assert len(plan_events) == 2


@pytest.mark.asyncio
async def test_approval_modes_session_allow_and_slash_mode(tmp_path: Path) -> None:
    policy = PolicyEngine(approval_mode="guarded")
    # Guarded mode asks before file writes and bash, but allows reads
    assert policy.evaluate("read_file", {"path": "a.py"}, str(tmp_path)).decision == "allow"
    assert policy.evaluate("write_file", {"path": "a.py", "content": "x"}, str(tmp_path)).decision == "ask"
    assert policy.evaluate("bash", {"command": "echo hi"}, str(tmp_path)).decision == "ask"

    # Pressing [A] Always for write_file allows it for the session while bash still asks
    policy.allow_tool_for_session("write_file")
    assert policy.evaluate("write_file", {"path": "a.py", "content": "x"}, str(tmp_path)).decision == "allow"
    assert policy.evaluate("bash", {"command": "echo hi"}, str(tmp_path)).decision == "ask"

    # Auto mode allows file edits & tests, asks for bg_start and git commit
    policy.set_approval_mode("auto")
    assert policy.evaluate("edit_file", {"path": "a.py"}, str(tmp_path)).decision == "allow"
    assert policy.evaluate("bg_start", {"command": "python app.py"}, str(tmp_path)).decision == "ask"
    assert policy.evaluate("git", {"action": "commit"}, str(tmp_path)).decision == "ask"

    # Overdrive mode auto-allows workspace actions, but STILL enforces critical_deny!
    policy.set_approval_mode("overdrive")
    assert policy.evaluate("bg_start", {"command": "python app.py"}, str(tmp_path)).decision == "allow"
    assert policy.evaluate("git", {"action": "commit"}, str(tmp_path)).decision == "allow"
    assert policy.evaluate("bash", {"command": "rm -rf /"}, str(tmp_path)).decision == "critical_deny"

    # Verify `/mode` slash command via HarnessClient
    reg = ProviderRegistry()
    reg.register(MockProvider("m"))
    sess = SessionController("sess_mode", cwd=str(tmp_path))
    esc = EscalationEngine(LadderPolicy(ModelSpec("m", "c"), ModelSpec("m", "f")))
    client = HarnessClient(
        session=sess,
        escalation=esc,
        router=ModelRouter(reg, esc),
        validation_gate=ValidationGate(GateRulesConfig(cwd=str(tmp_path))),
        budget_limits=BudgetLimits(),
        run_task=lambda _p, _d: asyncio.sleep(0),  # type: ignore[arg-type, return-value]
        policy=policy,
    )
    await handle_slash_command("/mode review", client)
    assert client.get_snapshot().approval_mode == "guarded"
    await handle_slash_command("/mode turbo", client)
    assert client.get_snapshot().approval_mode == "overdrive"
