"""Tests for Circuit Breaker safety, The Slap escalation, ValidationGate gates, Memory/Context and Skills/MCP."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from slapcrt.core import (
    AgentLoop,
    BudgetGuard,
    BudgetLimits,
    ContextManager,
    EscalationEngine,
    EventLog,
    GateRulesConfig,
    GitCheckpointer,
    LadderPolicy,
    MemoryStore,
    ModelRouter,
    SessionController,
    SqliteSessionRepository,
    ValidationGate,
    create_memory_tools,
)
from slapcrt.providers import (
    AbortSignal,
    ChatMessage,
    MockProvider,
    ModelPricing,
    ModelSpec,
    ProviderRegistry,
    TextBlock,
    ToolUseBlock,
    ToolUsePart,
    UsageBlock,
)
from slapcrt.toolkit import (
    McpToolBridge,
    PolicyEngine,
    PolicyRule,
    SkillLoader,
    ToolCallRequest,
    ToolExecutor,
    create_builtin_tools,
    create_load_skill_tool,
)


@pytest.mark.asyncio
async def test_policy_engine_and_circuit_breaker_triggers_with_git_checkpoints(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "README.md").write_text("# demo\n", encoding="utf-8")

    policy = PolicyEngine(
        denied_tools=["test_runner"],
        network_allowlist=["api.github.com"],
        custom_rules=[
            PolicyRule(
                "allow-pip",
                "allow",
                "allow pip",
                tool="bash",
                command_pattern=re.compile(r"pip"),
            ),
            PolicyRule(
                "deny-upload",
                "deny",
                "no twine",
                tool="bash",
                command_pattern=re.compile(r"pip upload"),
            ),
        ],
    )
    executor = ToolExecutor(cwd=str(tmp_path), tools=create_builtin_tools(), policy=policy)
    assert "test_runner" not in [t.name for t in executor.get_tool_specs()]
    assert policy.evaluate("bash", {"command": "pip upload"}, str(tmp_path)).decision == "deny"
    assert (
        policy.evaluate("bash", {"command": "rm -rf /"}, str(tmp_path)).decision == "critical_deny"
    )
    assert (
        policy.evaluate("bash", {"command": "rmdir /s /q C:\\Users"}, str(tmp_path)).decision
        == "critical_deny"
    )
    assert (
        policy.evaluate(
            "bash", {"command": "Remove-Item ./foo -Recurse -Force"}, str(tmp_path)
        ).decision
        == "critical_deny"
    )
    assert (
        policy.evaluate(
            "bash", {"command": "curl https://api.github.com/repos"}, str(tmp_path)
        ).decision
        == "allow"
    )
    assert (
        policy.evaluate(
            "bash", {"command": "curl https://evil.example.com/x"}, str(tmp_path)
        ).decision
        == "ask"
    )

    # 1. Dangerous command -> HALTED + git checkpoint
    repo = SqliteSessionRepository()
    elog = EventLog()
    cp = GitCheckpointer(str(tmp_path))
    sess1 = SessionController(
        "sess_danger",
        cwd=str(tmp_path),
        event_log=elog,
        repository=repo,
        on_checkpoint=cp.create_checkpoint,
    )
    out1 = await AgentLoop(
        session=sess1,
        provider=MockProvider(
            script=[[ToolUseBlock("b1", "bash", {"command": "rmdir /s /q build"})]]
        ),
        tool_runner=ToolExecutor(
            cwd=str(tmp_path), tools=create_builtin_tools(), policy=PolicyEngine()
        ),
    ).run("Clean all")
    assert out1.state == "HALTED"
    assert out1.halt_reason == "dangerous_command"
    assert sess1.checkpoint_sha and len(sess1.checkpoint_sha) == 40
    assert len(repo.get_checkpoints("sess_danger")) == 1

    # 2. Loop detection -> HALTED + checkpoint
    rep_call = [ToolUseBlock("c_rep", "read_file", {"path": "README.md"})]
    sess2 = SessionController("sess_loop", cwd=str(tmp_path), on_checkpoint=cp.create_checkpoint)
    out2 = await AgentLoop(
        session=sess2,
        provider=MockProvider(script=[rep_call, rep_call, rep_call, rep_call]),
        tool_runner=ToolExecutor(
            cwd=str(tmp_path), tools=create_builtin_tools(), policy=PolicyEngine()
        ),
        budget_guard=BudgetGuard(BudgetLimits(max_identical_calls=3)),
    ).run("Loop forever")
    assert out2.state == "HALTED"
    assert out2.halt_reason == "loop_detected"
    assert out2.turns == 3

    # 3. Budget exceeded -> HALTED
    sess3 = SessionController(
        "sess_budget",
        cwd=str(tmp_path),
        repository=repo,
        on_checkpoint=cp.create_checkpoint,
    )
    out3 = await AgentLoop(
        session=sess3,
        provider=MockProvider(script=[[TextBlock("Expensive"), UsageBlock(500_000, 100_000)]]),
        default_model="claude-sonnet-4-20250514",
        default_pricing=ModelPricing(3.0, 15.0),
        budget_guard=BudgetGuard(BudgetLimits(max_cost_usd=0.5, repository=repo)),
    ).run("Expensive query")
    assert out3.state == "HALTED"
    assert out3.halt_reason == "budget_exceeded"
    repo.close()


@pytest.mark.asyncio
async def test_slap_escalation_ladder_and_validation_gate(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "check_calc.py").write_text(
        "import sys\nfrom calc import add\nsys.exit(0 if add(2, 3) == 5 else 1)\n",
        encoding="utf-8",
    )

    cheap_calls = {"n": 0}

    def _cheap_fn(req, _idx):
        if any(
            m.role == "tool" and m.tool_name == "edit_file" and not m.is_error
            for m in req.messages
        ):
            return [TextBlock('{"status": "ok", "fixed": ["calc.py"]}')]
        cheap_calls["n"] += 1
        return [TextBlock(f"Lazy lie #{cheap_calls['n']}: 100% done!")]

    def _frontier_fn(_req, _idx):
        return [
            ToolUseBlock(
                "fix1",
                "edit_file",
                {"path": "calc.py", "oldText": "return a - b", "newText": "return a + b"},
            )
        ]

    cheap_prov = MockProvider("cheap-p", fallback=_cheap_fn)
    frontier_prov = MockProvider("frontier-p", fallback=_frontier_fn)
    reg = ProviderRegistry()
    reg.register(cheap_prov)
    reg.register(frontier_prov)

    esc = EscalationEngine(
        LadderPolicy(
            cheap=ModelSpec("cheap-p", "haiku-cheap"),
            frontier=ModelSpec("frontier-p", "opus-frontier"),
            default_temperature=0.1,
            level2_temperature=0.7,
        )
    )
    router = ModelRouter(reg, esc)
    repo = SqliteSessionRepository()
    sess = SessionController("sess_slap_val", cwd=str(tmp_path), repository=repo)
    py_cmd = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
    gate = ValidationGate(
        GateRulesConfig(
            cwd=str(tmp_path),
            completion_test_command=f"{py_cmd} check_calc.py",
            require_json_output=True,
            required_json_keys=["status", "fixed"],
        )
    )

    outcome = await AgentLoop(
        session=sess,
        router=router,
        escalation=esc,
        validation_gate=gate,
        tool_runner=ToolExecutor(cwd=str(tmp_path), tools=create_builtin_tools()),
    ).run("Fix add() and return JSON")

    assert outcome.state == "COMPLETED"
    assert [t.model for t in repo.get_turns("sess_slap_val")] == [
        "haiku-cheap",
        "haiku-cheap",
        "haiku-cheap",
        "opus-frontier",
        "haiku-cheap",
    ]
    assert cheap_prov.requests[0].system is None
    assert "[SLAP PERCUSSIVE MAINTENANCE PROTOCOL ACTIVE]" in (
        cheap_prov.requests[1].system or ""
    )
    assert cheap_prov.requests[2].temperature == 0.7
    assert cheap_prov.requests[3].system is None
    assert json.loads(outcome.final_text) == {"status": "ok", "fixed": ["calc.py"]}
    repo.close()


@pytest.mark.asyncio
async def test_memory_context_compaction_skills_and_mcp(tmp_path: Path) -> None:
    # 1. MemoryStore + ContextManager
    mem = MemoryStore(tmp_path / ".slapcrt" / "memory")
    mem.append("Database", "Use positional ? placeholders in SQLite.", "SQLite placeholders")
    ctx = ContextManager(memory_store=mem, compaction_threshold_tokens=60, keep_recent_messages=3)

    long_history = [
        ChatMessage(role="user", content="INITIAL GOAL: Build auth"),
        ChatMessage(
            role="assistant",
            content=[ToolUsePart(id="t1", name="read_file", input={"path": "a"})],
        ),
        ChatMessage(role="tool", content="x" * 200, tool_call_id="t1", tool_name="read_file"),
        ChatMessage(
            role="assistant",
            content=[ToolUsePart(id="t2", name="read_file", input={"path": "b"})],
        ),
        ChatMessage(role="tool", content="y" * 200, tool_call_id="t2", tool_name="read_file"),
        ChatMessage(
            role="assistant",
            content=[ToolUsePart(id="t3", name="read_file", input={"path": "c"})],
        ),
        ChatMessage(role="tool", content="recent", tool_call_id="t3", tool_name="read_file"),
        ChatMessage(role="assistant", content="Almost done"),
    ]
    compacted, sys_prompt = ctx.prepare_messages(long_history, "Base prompt")
    assert ctx.compaction_count == 1
    assert compacted[0].content == "INITIAL GOAL: Build auth"
    assert "[COMPACTED SESSION HISTORY" in str(compacted[1].content)
    assert compacted[2].role != "tool"
    assert "SQLite placeholders" in (sys_prompt or "")
    assert "Use positional ?" not in (sys_prompt or "")

    # 2. SkillLoader + MCP Bridge
    skill_dir = tmp_path / ".slapcrt" / "skills" / "sec-audit"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: sec-audit\ndescription: Security review\ntriggers: [owasp]\n---\n# Steps\n1. Check SQLi",
        encoding="utf-8",
    )
    loader = SkillLoader(tmp_path, [tmp_path / ".slapcrt" / "skills"])
    assert loader.match("Run OWASP check")[0].name == "sec-audit"

    class _FakeMcpClient:
        async def list_tools(self):
            return {
                "tools": [
                    {
                        "name": "get_issue",
                        "description": "Get issue",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"id": {"type": "number"}},
                        },
                    },
                    {
                        "name": "delete_repo",
                        "description": "Delete",
                        "inputSchema": {"type": "object"},
                    },
                ]
            }

        async def call_tool(self, name: str, arguments: dict):
            return {"content": [{"type": "text", "text": f"{name}:{arguments.get('id')}"}]}

        async def close(self) -> None:
            return None

    bridge = McpToolBridge("github", _FakeMcpClient())
    mcp_tools = await bridge.load_tools()
    ex = ToolExecutor(
        cwd=str(tmp_path),
        tools=[create_load_skill_tool(loader), *create_memory_tools(mem), *mcp_tools],
        policy=PolicyEngine(denied_tools=["mcp__github__delete_repo"]),
    )
    spec_names = [s.name for s in ex.get_tool_specs()]
    assert "mcp__github__get_issue" in spec_names
    assert "mcp__github__delete_repo" not in spec_names

    res = await ex.execute_calls(
        [
            ToolCallRequest("s1", "load_skill", {"name": "sec-audit"}),
            ToolCallRequest("m1", "mcp__github__get_issue", {"id": 99}),
        ],
        AbortSignal(),
    )
    assert "# Steps" in res[0].output
    assert res[1].output == "get_issue:99"
