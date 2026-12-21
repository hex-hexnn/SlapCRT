"""
Module `slapcrt.cli.runtime` — assembly (Dependency Injection) of the whole harness, plus the offline demo mode.

This file wires all 4 layers (`providers`, `toolkit`, `core`, `tui`) into one ready-to-use
`SlapCrtRuntime` instance. It also contains `run_offline_demo_session()` — a complete E2E scenario
that runs without internet access and demonstrates:
1. The cheap model lying ("100% done!") while the test is red,
2. The error being caught by the `ValidationGate` (Gates),
3. Percussive Maintenance escalation (`The Slap`) `L1 (prompt) -> L2 (temperature) -> L3 (frontier model)`,
4. Fixing the `buggy.py` file on the frontier model,
5. Automatic return to the cheap model (`L0`) and a green final `completion_gate`!
"""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core import (
    AgentLoop,
    AgentRunOutcome,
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
    create_plan_tool,
)
from ..providers import (
    AnthropicProvider,
    ChatRequest,
    MockProvider,
    ModelPricing,
    ModelSpec,
    OpenAICompatibleProvider,
    OpenAIProvider,
    ProviderRegistry,
    StreamBlock,
    TextBlock,
    ToolUseBlock,
    mask_api_key,
    save_provider_config,
)
from ..toolkit import (
    ApprovalMode,
    BackgroundProcessManager,
    PolicyEngine,
    SkillLoader,
    ToolExecutor,
    create_background_tools,
    create_builtin_tools,
    create_load_skill_tool,
    create_search_tools_tool,
)
from ..tui import ConnectProviderInput, ConnectProviderResult, HarnessClient


@dataclass(slots=True)
class SlapCrtRuntime:
    cwd: str
    data_dir: Path
    repository: SqliteSessionRepository
    event_log: EventLog
    session: SessionController
    escalation: EscalationEngine
    router: ModelRouter
    validation_gate: ValidationGate
    client: HarnessClient
    bg_manager: BackgroundProcessManager | None = None

    def close(self) -> None:
        if self.bg_manager is not None:
            self.bg_manager.kill_all_sync()
        self.repository.close()


def create_slapcrt_runtime(
    cwd: str,
    mock_mode: bool = False,
    theme_id: str | None = None,
    mascot_id: str | None = None,
    approval_mode: ApprovalMode = "auto",
    max_cost_usd: float = 5.0,
    daily_cap_usd: float = 25.0,
    max_turns: int = 25,
    completion_test_command: str | None = None,
    require_json_output: bool = False,
    session_id: str | None = None,
    auto_approve_ask_in_headless: bool = False,
) -> SlapCrtRuntime:
    data_dir = Path(cwd) / ".slapcrt"
    data_dir.mkdir(parents=True, exist_ok=True)

    event_log = EventLog(data_dir / "events")
    repository = SqliteSessionRepository(data_dir / "slapcrt.sqlite")
    checkpointer = GitCheckpointer(cwd)
    memory_store = MemoryStore(data_dir / "memory")
    skill_loader = SkillLoader(cwd)

    registry, ladder_policy = _setup_registry_and_ladder(cwd, mock_mode)

    session = SessionController(
        session_id=session_id,
        title="Mock SlapCRT Session" if mock_mode else "SlapCRT Coding Session",
        cwd=cwd,
        event_log=event_log,
        repository=repository,
        on_checkpoint=checkpointer.create_checkpoint,
    )

    escalation = EscalationEngine(ladder_policy)
    router = ModelRouter(registry, escalation)
    policy = PolicyEngine(approval_mode=approval_mode)
    bg_manager = BackgroundProcessManager()

    validation_gate = ValidationGate(
        GateRulesConfig(
            cwd=cwd,
            completion_test_command=completion_test_command,
            require_json_output=require_json_output,
            policy=policy,
        )
    )

    budget_limits = BudgetLimits(
        max_cost_usd=max_cost_usd,
        daily_cap_usd=daily_cap_usd,
        max_turns=max_turns,
        repository=repository,
    )

    context_manager = ContextManager(memory_store=memory_store)
    client_holder: dict[str, HarnessClient] = {}

    async def _ask_permission(
        tool_name: str, tool_input: dict[str, Any], reason: str | None
    ) -> bool:
        if auto_approve_ask_in_headless:
            return True
        active_client = client_holder.get("client")
        if active_client is None:
            return False
        return await active_client.request_permission(tool_name, tool_input, reason)

    tool_executor = ToolExecutor(
        cwd=cwd,
        tools=[
            *create_builtin_tools(test_command=completion_test_command or "pytest"),
            *create_background_tools(bg_manager),
            *create_memory_tools(memory_store),
            create_plan_tool(session),
            create_load_skill_tool(skill_loader),
        ],
        policy=policy,
        on_ask_permission=_ask_permission,
        defer_secondary_tools=True,
    )
    tool_executor.register(create_search_tools_tool(tool_executor))

    is_win = sys.platform == "win32"
    py_exec = f'& "{sys.executable}"' if is_win else f'"{sys.executable}"'
    shell_hint = (
        f"Environment: Windows (PowerShell 5.1). When using the `bash` tool, NEVER use POSIX syntax "
        f"(`&&`, `2>/dev/null`, `ls -la`, `head`); use `;` and PowerShell cmdlets (e.g., `Get-ChildItem`). "
        f"To execute Python scripts reliably, use `{py_exec} <script.py>`."
        if is_win
        else f"Environment: {sys.platform} (/bin/sh). Python executable: `{py_exec}`."
    )

    deferred_cats = sorted({cat for _, cat in tool_executor.get_deferred_catalog()})
    deferred_hint = (
        f"Additional deferred tools ({', '.join(deferred_cats)}) can be unlocked on demand via `search_tools(query)`."
        if deferred_cats
        else ""
    )

    skill_catalog = skill_loader.format_catalog()
    prompt_parts = [
        "You are SlapCRT (`slapcrt`), a disciplined coding agent running inside a deterministic verification harness.",
        "Do NOT call tools for simple greetings, small talk, or general questions — reply directly in plain text unless the user asks you to inspect, modify, or run something in the workspace.",
        "When performing coding tasks, always verify file contents and test results rather than assuming success.",
        shell_hint,
        deferred_hint,
        f"Workspace directory: {cwd}",
        skill_catalog,
    ]
    base_system_prompt = "\n\n".join(p for p in prompt_parts if p)

    async def _run_task(
        prompt: str, on_delta: Callable[[str], None]
    ) -> AgentRunOutcome:
        loop = AgentLoop(
            session=session,
            router=router,
            escalation=escalation,
            validation_gate=validation_gate,
            budget_guard=BudgetGuard(budget_limits),
            context_manager=context_manager,
            tool_runner=tool_executor,
            system_prompt=base_system_prompt,
            max_turns=budget_limits.max_turns or 25,
            on_text_delta=on_delta,
        )
        return await loop.run(prompt)

    async def _on_connect(inp: ConnectProviderInput) -> ConnectProviderResult:
        cheap_m = inp.cheap_model or (
            "claude-3-5-haiku-latest" if inp.kind == "anthropic" else "gpt-4o-mini"
        )
        frontier_m = inp.frontier_model or (
            "claude-sonnet-4-20250514" if inp.kind == "anthropic" else "gpt-4o"
        )

        if inp.kind == "anthropic":
            if not inp.api_key:
                return ConnectProviderResult(False, "Anthropic requires an API key.")
            registry.register(
                AnthropicProvider(
                    api_key=inp.api_key,
                    provider_id=inp.provider_id,
                    base_url=inp.base_url or "https://api.anthropic.com/v1",
                )
            )
        elif inp.kind == "openai":
            if not inp.api_key:
                return ConnectProviderResult(False, "OpenAI requires an API key.")
            registry.register(
                OpenAIProvider(
                    api_key=inp.api_key,
                    provider_id=inp.provider_id,
                    base_url=inp.base_url or "https://api.openai.com/v1",
                )
            )
        else:
            registry.register(
                OpenAICompatibleProvider(
                    provider_id=inp.provider_id,
                    base_url=inp.base_url or "http://127.0.0.1:11434/v1",
                    api_key=inp.api_key,
                )
            )

        escalation.update_models(
            ModelSpec(provider_id=inp.provider_id, model=cheap_m),
            ModelSpec(provider_id=inp.provider_id, model=frontier_m),
        )

        cfg_path = ProviderRegistry.get_default_config_path()
        entry: dict[str, Any] = {"kind": inp.kind}
        if inp.base_url:
            entry["baseUrl"] = inp.base_url
        if inp.api_key:
            entry["apiKey"] = inp.api_key
        if inp.kind == "anthropic":
            entry["enablePromptCaching"] = True

        save_provider_config(
            provider_id=inp.provider_id,
            entry=entry,
            cheap_model=cheap_m,
            frontier_model=frontier_m,
            config_path=cfg_path,
        )

        url_note = f" @ {inp.base_url}" if inp.base_url else ""
        return ConnectProviderResult(
            ok=True,
            summary="\n".join(
                [
                    f'Connected "{inp.provider_id}" ({inp.kind}){url_note}',
                    f"Key: {mask_api_key(inp.api_key)} (saved to {cfg_path})",
                    f"Active ladder: {cheap_m} (cheap) -> {frontier_m} (frontier)",
                ]
            ),
        )

    client = HarnessClient(
        session=session,
        escalation=escalation,
        router=router,
        validation_gate=validation_gate,
        budget_limits=budget_limits,
        run_task=_run_task,
        on_connect_provider=_on_connect,
        policy=policy,
        context_manager=context_manager,
        tool_executor=tool_executor,
        system_prompt=base_system_prompt,
        initial_theme_id=theme_id,
        initial_mascot_id=mascot_id,
    )
    client_holder["client"] = client

    return SlapCrtRuntime(
        cwd=cwd,
        data_dir=data_dir,
        repository=repository,
        event_log=event_log,
        session=session,
        escalation=escalation,
        router=router,
        validation_gate=validation_gate,
        client=client,
        bg_manager=bg_manager,
    )


def _setup_registry_and_ladder(
    cwd: str, mock_mode: bool
) -> tuple[ProviderRegistry, LadderPolicy]:
    if mock_mode:
        registry = ProviderRegistry()
        cheap_failures = {"count": 0}
        buggy_path = Path(cwd) / "buggy.py"

        def _cheap_fallback(req: ChatRequest, _idx: int) -> list[StreamBlock]:
            has_fixed = any(
                m.role == "tool" and m.tool_name == "edit_file" and not m.is_error
                for m in req.messages
            )
            if has_fixed:
                return [
                    TextBlock(
                        text="Fix verified on frontier escalation and returned to cheap model. All checks green."
                    )
                ]

            cheap_failures["count"] += 1
            if cheap_failures["count"] <= 3 and buggy_path.exists():
                return [
                    TextBlock(
                        text=f"Attempt #{cheap_failures['count']} on cheap model: looks fine to me, 100% done!"
                    )
                ]

            last_user = next((m for m in reversed(req.messages) if m.role == "user"), None)
            preview = str(last_user.content)[:80] if last_user else ""
            return [
                TextBlock(
                    text=f'[Mock cheap model] Processed request: "{preview}". Try /slap, /mascot, /themes, /gates, /ladder, /budget, or /halt.'
                )
            ]

        def _frontier_fallback(_req: ChatRequest, _idx: int) -> list[StreamBlock]:
            if buggy_path.exists():
                return [
                    TextBlock(
                        text="[Frontier model] Found the arithmetic bug in buggy.py. Applying exact fix now."
                    ),
                    ToolUseBlock(
                        id="frontier_fix_1",
                        name="edit_file",
                        input={
                            "path": "buggy.py",
                            "oldText": "return a * b  # BUG",
                            "newText": "return a + b",
                        },
                    ),
                ]
            return [TextBlock(text="[Mock frontier model] Deep reasoning step complete.")]

        registry.register(MockProvider(provider_id="mock-cheap", fallback=_cheap_fallback))
        registry.register(MockProvider(provider_id="mock-frontier", fallback=_frontier_fallback))
        registry.set_pricing("mock-haiku-cheap", ModelPricing(0.25, 1.25))
        registry.set_pricing("mock-opus-frontier", ModelPricing(3.0, 15.0))

        return registry, LadderPolicy(
            cheap=ModelSpec(provider_id="mock-cheap", model="mock-haiku-cheap"),
            frontier=ModelSpec(provider_id="mock-frontier", model="mock-opus-frontier"),
        )

    registry, config = ProviderRegistry.from_environment_and_file()
    ladder_file = Path(cwd) / ".slapcrt" / "ladder.json"
    if ladder_file.exists():
        return registry, EscalationEngine.load_policy_from_file(ladder_file)

    ids = registry.list_ids()
    if not ids:
        raise RuntimeError(
            "No BYOK model providers configured. Run `slapcrt auth` to configure your API key, "
            "set ANTHROPIC_API_KEY / OPENAI_API_KEY, or run with --mock."
        )

    models_cfg = config.get("models") or {}
    cheap_cfg = models_cfg.get("cheap")
    frontier_cfg = models_cfg.get("frontier")

    if isinstance(cheap_cfg, dict) and isinstance(frontier_cfg, dict):
        return registry, LadderPolicy(
            cheap=ModelSpec(cheap_cfg["providerId"], cheap_cfg["model"]),
            frontier=ModelSpec(frontier_cfg["providerId"], frontier_cfg["model"]),
        )

    if "anthropic" in ids:
        return registry, LadderPolicy(
            cheap=ModelSpec("anthropic", "claude-3-5-haiku-latest"),
            frontier=ModelSpec("anthropic", "claude-sonnet-4-20250514"),
        )
    if "openai" in ids:
        return registry, LadderPolicy(
            cheap=ModelSpec("openai", "gpt-4o-mini"),
            frontier=ModelSpec("openai", "gpt-4o"),
        )

    first_id = ids[0]
    return registry, LadderPolicy(
        cheap=ModelSpec(first_id, "qwen2.5-coder:7b"),
        frontier=ModelSpec(first_id, "qwen2.5-coder:32b"),
    )


async def run_offline_demo_session() -> dict[str, Any]:
    """Runs a full, reproducible offline demo scenario in a temporary directory."""
    demo_dir = Path(tempfile.mkdtemp(prefix="slapcrt-e2e-demo-"))
    (demo_dir / "buggy.py").write_text(
        "def add_nums(a: int, b: int) -> int:\n    return a * b  # BUG\n",
        encoding="utf-8",
    )
    (demo_dir / "verify.py").write_text(
        "import sys\nfrom buggy import add_nums\nif add_nums(2, 3) != 5:\n"
        "    print('FAIL: expected 5, got', add_nums(2, 3), file=sys.stderr)\n"
        "    sys.exit(1)\nprint('PASS: add_nums(2, 3) == 5')\n",
        encoding="utf-8",
    )

    # We use exactly the same Python interpreter (`sys.executable`); in Windows PowerShell,
    # invoking a quoted path requires the `&` operator.
    py_cmd = f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'
    test_cmd = f"{py_cmd} verify.py"
    runtime = create_slapcrt_runtime(
        cwd=str(demo_dir),
        mock_mode=True,
        completion_test_command=test_cmd,
    )

    try:
        outcome = await runtime.client.run_prompt(
            "Fix add_nums(a, b) in buggy.py so verify.py passes"
        )
        if outcome is None:
            raise RuntimeError("Demo session failed to start")
        events = runtime.event_log.replay(runtime.session.id)
        turns = runtime.repository.get_turns(runtime.session.id)
        log_path = str(runtime.event_log.get_file_path(runtime.session.id))
        return {
            "outcome": outcome,
            "event_types": [str(e.get("type")) for e in events],
            "models_used": [t.model for t in turns],
            "event_log_path": log_path,
        }
    finally:
        runtime.close()
