"""
Module `slapcrt.evals.runner` — isolated benchmark execution engine with A/B strategy comparison.

Supports:
- Strategies:
  - `ladder`: default SlapCRT cost-arbitrage escalation (`L0 cheap -> L1 -> L2 -> L3 frontier -> L0`),
  - `frontier-only`: runs every turn directly on the frontier model (baseline cost reference),
  - `cheap-only`: pins all levels to the cheap model (measures raw cheap-model pass rate).
- Modes:
  - `--mock` (`mock_mode=True`): deterministic 3-second offline execution at $0.00 API spend,
  - `--live` (`mock_mode=False`): real BYOK providers with a hard suite-level USD budget cap.
- A/B comparison (`run_ab_benchmark`): runs `ladder` vs `frontier-only` side by side and computes
  exact USD cost savings (%), pass-rate delta, and per-task routing differences.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..core import (
    AgentLoop,
    BudgetGuard,
    BudgetLimits,
    ContextManager,
    EscalationEngine,
    EventLog,
    GateRulesConfig,
    GitCheckpointer,
    LadderPolicy,
    ModelRouter,
    SessionController,
    SqliteSessionRepository,
    ValidationGate,
)
from ..providers import (
    ChatRequest,
    MockProvider,
    ModelPricing,
    ModelSpec,
    ProviderRegistry,
    StreamBlock,
    TextBlock,
)
from ..toolkit import PolicyEngine, ToolExecutor, create_builtin_tools
from .dataset import EvalTask, build_builtin_eval_tasks
from .telemetry import SessionTelemetry, TrajectoryAnalyzer

EvalStrategy = Literal["ladder", "frontier-only", "cheap-only"]


@dataclass(slots=True)
class EvalTaskResult:
    """Complete execution result and telemetry for a single benchmark task."""

    task_id: str
    title: str
    category: str
    strategy: EvalStrategy
    passed: bool
    failure_reason: str | None
    telemetry: SessionTelemetry
    event_log_path: str
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, include_events: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "task_id": self.task_id,
            "title": self.title,
            "category": self.category,
            "strategy": self.strategy,
            "passed": self.passed,
            "failure_reason": self.failure_reason,
            "telemetry": self.telemetry.to_dict(),
            "event_log_path": self.event_log_path,
        }
        if include_events:
            data["events"] = self.events
        return data


@dataclass(slots=True)
class EvalRunReport:
    """Aggregated report for an entire evaluation suite run under one routing strategy."""

    run_id: str
    created_at: int
    mode: Literal["mock", "live"]
    strategy: EvalStrategy
    results: list[EvalTaskResult]
    total_duration_ms: int
    budget_cap_usd: float | None = None
    budget_exhausted: bool = False

    @property
    def total_tasks(self) -> int:
        return len(self.results)

    @property
    def passed_tasks(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return round((self.passed_tasks / self.total_tasks) * 100.0, 1) if self.total_tasks else 0.0

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.telemetry.cost_usd for r in self.results), 8)

    @property
    def total_tokens_in(self) -> int:
        return sum(r.telemetry.tokens_in for r in self.results)

    @property
    def total_tokens_out(self) -> int:
        return sum(r.telemetry.tokens_out for r in self.results)

    @property
    def total_cache_read(self) -> int:
        return sum(r.telemetry.cache_read_tokens for r in self.results)

    @property
    def cache_hit_rate(self) -> float:
        return (
            round((self.total_cache_read / self.total_tokens_in) * 100.0, 1)
            if self.total_tokens_in
            else 0.0
        )

    @property
    def total_turns(self) -> int:
        return sum(r.telemetry.turns for r in self.results)

    @property
    def total_escalations(self) -> int:
        return sum(len(r.telemetry.escalations) for r in self.results)

    def aggregate_by_model(self) -> dict[str, dict[str, Any]]:
        agg: dict[str, dict[str, Any]] = {}
        for r in self.results:
            for model_name, mt in r.telemetry.by_model.items():
                slot = agg.setdefault(
                    model_name,
                    {
                        "model": model_name,
                        "turns": 0,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "cache_read_tokens": 0,
                        "cost_usd": 0.0,
                        "total_latency_ms": 0,
                    },
                )
                slot["turns"] += mt.turns
                slot["tokens_in"] += mt.tokens_in
                slot["tokens_out"] += mt.tokens_out
                slot["cache_read_tokens"] += mt.cache_read_tokens
                slot["cost_usd"] = round(slot["cost_usd"] + mt.cost_usd, 8)
                slot["total_latency_ms"] += mt.total_latency_ms
        return agg

    def to_dict(self, include_events: bool = False) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "mode": self.mode,
            "strategy": self.strategy,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "pass_rate": self.pass_rate,
            "total_cost_usd": self.total_cost_usd,
            "total_tokens_in": self.total_tokens_in,
            "total_tokens_out": self.total_tokens_out,
            "total_cache_read": self.total_cache_read,
            "cache_hit_rate": self.cache_hit_rate,
            "total_turns": self.total_turns,
            "total_escalations": self.total_escalations,
            "total_duration_ms": self.total_duration_ms,
            "budget_cap_usd": self.budget_cap_usd,
            "budget_exhausted": self.budget_exhausted,
            "by_model": self.aggregate_by_model(),
            "results": [r.to_dict(include_events=include_events) for r in self.results],
        }


@dataclass(slots=True)
class ABComparisonReport:
    """Side-by-side A/B benchmark comparing `ladder` (SlapCRT) vs `frontier-only`."""

    ladder: EvalRunReport
    frontier: EvalRunReport

    @property
    def cost_savings_usd(self) -> float:
        return round(self.frontier.total_cost_usd - self.ladder.total_cost_usd, 8)

    @property
    def cost_savings_pct(self) -> float:
        if self.frontier.total_cost_usd <= 0:
            return 0.0
        return round((self.cost_savings_usd / self.frontier.total_cost_usd) * 100.0, 1)

    @property
    def pass_rate_delta(self) -> float:
        return round(self.ladder.pass_rate - self.frontier.pass_rate, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cost_savings_usd": self.cost_savings_usd,
            "cost_savings_pct": self.cost_savings_pct,
            "pass_rate_delta": self.pass_rate_delta,
            "ladder": self.ladder.to_dict(),
            "frontier": self.frontier.to_dict(),
        }


class EvalRunner:
    """Executes benchmark tasks in isolated temporary workspaces and collects full telemetry."""

    def __init__(
        self,
        output_dir: str | Path,
        mock_mode: bool = True,
        max_suite_budget_usd: float | None = 2.0,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._mock_mode = mock_mode
        self._max_suite_budget_usd = max_suite_budget_usd

    async def run_suite(
        self,
        tasks: list[EvalTask] | None = None,
        strategy: EvalStrategy = "ladder",
    ) -> EvalRunReport:
        suite = tasks if tasks is not None else build_builtin_eval_tasks()
        run_id = f"eval_{uuid.uuid4().hex[:8]}"
        created_at = int(time.time() * 1000)
        run_events_dir = self._output_dir / "runs" / run_id / "events"
        run_events_dir.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        results: list[EvalTaskResult] = []
        spent_usd = 0.0
        budget_exhausted = False

        for task in suite:
            if (
                not self._mock_mode
                and self._max_suite_budget_usd is not None
                and spent_usd >= self._max_suite_budget_usd
            ):
                budget_exhausted = True
                break

            remaining = (
                max(0.05, self._max_suite_budget_usd - spent_usd)
                if (not self._mock_mode and self._max_suite_budget_usd is not None)
                else 5.0
            )
            res = await self._run_single_task(
                task=task,
                strategy=strategy,
                events_dir=run_events_dir,
                task_budget_usd=remaining,
            )
            results.append(res)
            spent_usd = round(spent_usd + res.telemetry.cost_usd, 8)

        total_ms = round((time.perf_counter() - started) * 1000)
        return EvalRunReport(
            run_id=run_id,
            created_at=created_at,
            mode="mock" if self._mock_mode else "live",
            strategy=strategy,
            results=results,
            total_duration_ms=total_ms,
            budget_cap_usd=self._max_suite_budget_usd,
            budget_exhausted=budget_exhausted,
        )

    async def run_ab_benchmark(
        self, tasks: list[EvalTask] | None = None
    ) -> ABComparisonReport:
        """Runs the same task suite under `ladder` and `frontier-only` for direct A/B comparison."""
        suite = tasks if tasks is not None else build_builtin_eval_tasks()
        ladder_report = await self.run_suite(tasks=suite, strategy="ladder")
        frontier_report = await self.run_suite(tasks=suite, strategy="frontier-only")
        return ABComparisonReport(ladder=ladder_report, frontier=frontier_report)

    async def _run_single_task(
        self,
        task: EvalTask,
        strategy: EvalStrategy,
        events_dir: Path,
        task_budget_usd: float,
    ) -> EvalTaskResult:
        work_dir = Path(tempfile.mkdtemp(prefix=f"slapcrt-eval-{task.id}-"))
        repo = SqliteSessionRepository()
        try:
            for rel_path, content in task.files.items():
                dest = work_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            if task.init_git:
                subprocess.run(
                    ["git", "init"], cwd=work_dir, check=False, capture_output=True
                )

            registry, policy_cfg = self._build_registry_and_policy(task, strategy, work_dir)
            event_log = EventLog(events_dir)
            session_id = f"{task.id}_{strategy}_{uuid.uuid4().hex[:4]}"
            checkpointer = GitCheckpointer(str(work_dir)) if task.init_git else None

            session = SessionController(
                session_id=session_id,
                title=f"Eval: {task.id} ({strategy})",
                cwd=str(work_dir),
                event_log=event_log,
                repository=repo,
                on_checkpoint=checkpointer.create_checkpoint if checkpointer else None,
            )

            escalation = EscalationEngine(policy_cfg)
            router = ModelRouter(registry, escalation)
            policy_engine = PolicyEngine(approval_mode="overdrive")
            gate = ValidationGate(
                GateRulesConfig(
                    cwd=str(work_dir),
                    completion_test_command=task.test_command,
                    require_json_output=task.require_json_output,
                    required_json_keys=task.required_json_keys,
                    policy=policy_engine,
                )
            )
            executor = ToolExecutor(
                cwd=str(work_dir),
                tools=create_builtin_tools(test_command=task.test_command or "pytest"),
                policy=policy_engine,
            )
            budget_guard = BudgetGuard(
                BudgetLimits(
                    max_cost_usd=task_budget_usd,
                    max_turns=task.max_turns,
                    max_identical_calls=task.max_identical_calls,
                    repository=repo,
                )
            )
            loop = AgentLoop(
                session=session,
                router=router,
                escalation=escalation,
                validation_gate=gate,
                budget_guard=budget_guard,
                context_manager=ContextManager(),
                tool_runner=executor,
                system_prompt=(
                    "You are SlapCRT running an automated evaluation task. "
                    "Inspect files, make minimal targeted edits, and verify your work."
                ),
                max_turns=task.max_turns,
            )

            outcome = await loop.run(task.prompt)
            log_path = event_log.get_file_path(session_id)
            telemetry, events = TrajectoryAnalyzer.from_jsonl_file(log_path)

            passed = outcome.state == task.expected_state
            failure_reason: str | None = None
            if not passed:
                failure_reason = (
                    f"Expected state {task.expected_state}, got {outcome.state}"
                    + (f" ({outcome.halt_reason})" if outcome.halt_reason else "")
                )
            elif (
                task.expected_halt_reason is not None
                and outcome.halt_reason != task.expected_halt_reason
            ):
                passed = False
                failure_reason = (
                    f"Expected halt_reason={task.expected_halt_reason}, got {outcome.halt_reason}"
                )

            return EvalTaskResult(
                task_id=task.id,
                title=task.title,
                category=task.category,
                strategy=strategy,
                passed=passed,
                failure_reason=failure_reason,
                telemetry=telemetry,
                event_log_path=str(log_path),
                events=events,
            )
        finally:
            repo.close()
            shutil.rmtree(work_dir, ignore_errors=True)

    def _build_registry_and_policy(
        self, task: EvalTask, strategy: EvalStrategy, work_dir: Path
    ) -> tuple[ProviderRegistry, LadderPolicy]:
        if self._mock_mode:
            registry = ProviderRegistry()

            def _cheap_fn(req: ChatRequest, idx: int) -> list[StreamBlock]:
                if task.mock_cheap is not None:
                    return task.mock_cheap(req, idx, work_dir)
                return [TextBlock("Mock cheap response.")]

            def _frontier_fn(req: ChatRequest, idx: int) -> list[StreamBlock]:
                if task.mock_frontier is not None:
                    return task.mock_frontier(req, idx, work_dir)
                return [TextBlock("Mock frontier response.")]

            registry.register(MockProvider("eval-cheap", fallback=_cheap_fn))
            registry.register(MockProvider("eval-frontier", fallback=_frontier_fn))
            # Realistic 12x price ratio between cheap (Haiku/Flash-class) and frontier (Sonnet/Opus-class)
            registry.set_pricing("eval-haiku-cheap", ModelPricing(0.25, 1.25, 0.03))
            registry.set_pricing("eval-opus-frontier", ModelPricing(3.0, 15.0, 0.30))

            cheap_spec = ModelSpec("eval-cheap", "eval-haiku-cheap")
            frontier_spec = ModelSpec("eval-frontier", "eval-opus-frontier")
            if strategy == "frontier-only":
                return registry, LadderPolicy(cheap=frontier_spec, frontier=frontier_spec)
            if strategy == "cheap-only":
                return registry, LadderPolicy(cheap=cheap_spec, frontier=cheap_spec)
            return registry, LadderPolicy(cheap=cheap_spec, frontier=frontier_spec)

        # Live BYOK mode
        registry, config = ProviderRegistry.from_environment_and_file()
        ids = registry.list_ids()
        if not ids:
            raise RuntimeError(
                "No BYOK providers configured for --live evals. Run `python slapcrt.py auth` first."
            )

        models_cfg = config.get("models") or {}
        cheap_cfg = models_cfg.get("cheap")
        frontier_cfg = models_cfg.get("frontier")
        if isinstance(cheap_cfg, dict) and isinstance(frontier_cfg, dict):
            cheap_spec = ModelSpec(cheap_cfg["providerId"], cheap_cfg["model"])
            frontier_spec = ModelSpec(frontier_cfg["providerId"], frontier_cfg["model"])
        elif "anthropic" in ids:
            cheap_spec = ModelSpec("anthropic", "claude-3-5-haiku-latest")
            frontier_spec = ModelSpec("anthropic", "claude-sonnet-4-20250514")
        elif "openai" in ids:
            cheap_spec = ModelSpec("openai", "gpt-4o-mini")
            frontier_spec = ModelSpec("openai", "gpt-4o")
        else:
            cheap_spec = ModelSpec(ids[0], "qwen2.5-coder:7b")
            frontier_spec = ModelSpec(ids[0], "qwen2.5-coder:32b")

        if strategy == "frontier-only":
            return registry, LadderPolicy(cheap=frontier_spec, frontier=frontier_spec)
        if strategy == "cheap-only":
            return registry, LadderPolicy(cheap=cheap_spec, frontier=cheap_spec)
        return registry, LadderPolicy(cheap=cheap_spec, frontier=frontier_spec)
