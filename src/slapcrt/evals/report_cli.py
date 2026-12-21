"""
Module `slapcrt.evals.report_cli` — Rich terminal reports for eval runs, A/B comparisons,
baseline regression diffs, and JSONL event-sourcing replay.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ..core.events import SessionEvent
from .regression import RegressionReport
from .runner import ABComparisonReport, EvalRunReport
from .telemetry import SessionTelemetry


def render_run_report(report: EvalRunReport, console: Console | None = None) -> None:
    """Prints a structured Rich summary, per-task breakdown, and per-model cost attribution."""
    con = console or Console()
    header = (
        f"[bold]Run ID:[/bold] {report.run_id}   "
        f"[bold]Mode:[/bold] {report.mode}   "
        f"[bold]Strategy:[/bold] {report.strategy}\n"
        f"[bold]Pass Rate:[/bold] [{'green' if report.pass_rate == 100 else 'yellow'}]"
        f"{report.passed_tasks}/{report.total_tasks} ({report.pass_rate:.1f}%)[/]   "
        f"[bold]Total Cost:[/bold] ${report.total_cost_usd:.6f}   "
        f"[bold]Cache Hit:[/bold] {report.cache_hit_rate:.1f}%   "
        f"[bold]Turns:[/bold] {report.total_turns}   "
        f"[bold]Escalations:[/bold] {report.total_escalations}   "
        f"[bold]Duration:[/bold] {report.total_duration_ms}ms"
    )
    con.print(Panel(header, title="SLAPCRT EVAL SUMMARY", border_style="bright_magenta"))

    task_tbl = Table(title="Per-Task Results", show_lines=False)
    task_tbl.add_column("Task ID", style="bold")
    task_tbl.add_column("Category", style="dim")
    task_tbl.add_column("Status", justify="center")
    task_tbl.add_column("Turns", justify="right")
    task_tbl.add_column("Slaps", justify="right")
    task_tbl.add_column("Tokens (in/out)", justify="right")
    task_tbl.add_column("Cost USD", justify="right")
    task_tbl.add_column("Models Used", style="dim")

    for r in report.results:
        t = r.telemetry
        status = "[bold green]PASS[/bold green]" if r.passed else "[bold red]FAIL[/bold red]"
        models_short = " -> ".join(dict.fromkeys(t.model_sequence)) or "-"
        task_tbl.add_row(
            r.task_id,
            r.category,
            status,
            str(t.turns),
            str(len(t.escalations)),
            f"{t.tokens_in}/{t.tokens_out}",
            f"${t.cost_usd:.6f}",
            models_short,
        )
    con.print(task_tbl)

    model_agg = report.aggregate_by_model()
    if model_agg:
        m_tbl = Table(title="Telemetry & Cost Attribution by Model")
        m_tbl.add_column("Model", style="bold")
        m_tbl.add_column("Turns", justify="right")
        m_tbl.add_column("Tokens In", justify="right")
        m_tbl.add_column("Tokens Out", justify="right")
        m_tbl.add_column("Cache Read", justify="right")
        m_tbl.add_column("Cost USD", justify="right")
        for m in model_agg.values():
            m_tbl.add_row(
                str(m["model"]),
                str(m["turns"]),
                str(m["tokens_in"]),
                str(m["tokens_out"]),
                str(m["cache_read_tokens"]),
                f"${float(m['cost_usd']):.6f}",
            )
        con.print(m_tbl)


def render_ab_report(ab: ABComparisonReport, console: Console | None = None) -> None:
    """Prints a side-by-side A/B comparison table (`ladder` vs `frontier-only`)."""
    con = console or Console()
    tbl = Table(title="A/B Strategy Benchmark: Slap Ladder (L0->L3) vs Frontier-Only")
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Slap Ladder (L0->L3)", justify="right", style="cyan")
    tbl.add_column("Frontier-Only", justify="right", style="yellow")
    tbl.add_column("Delta / Savings", justify="right", style="bold green")

    tbl.add_row(
        "Pass Rate",
        f"{ab.ladder.passed_tasks}/{ab.ladder.total_tasks} ({ab.ladder.pass_rate:.1f}%)",
        f"{ab.frontier.passed_tasks}/{ab.frontier.total_tasks} ({ab.frontier.pass_rate:.1f}%)",
        f"{ab.pass_rate_delta:+.1f}%",
    )
    tbl.add_row(
        "Total Cost (USD)",
        f"${ab.ladder.total_cost_usd:.6f}",
        f"${ab.frontier.total_cost_usd:.6f}",
        f"-${ab.cost_savings_usd:.6f} ({ab.cost_savings_pct:.1f}% saved)",
    )
    tbl.add_row(
        "Total Turns",
        str(ab.ladder.total_turns),
        str(ab.frontier.total_turns),
        f"{ab.ladder.total_turns - ab.frontier.total_turns:+d}",
    )
    tbl.add_row(
        "Cache Hit Rate",
        f"{ab.ladder.cache_hit_rate:.1f}%",
        f"{ab.frontier.cache_hit_rate:.1f}%",
        f"{ab.ladder.cache_hit_rate - ab.frontier.cache_hit_rate:+.1f}%",
    )
    tbl.add_row(
        "Escalations (Slaps)",
        str(ab.ladder.total_escalations),
        str(ab.frontier.total_escalations),
        f"{ab.ladder.total_escalations - ab.frontier.total_escalations:+d}",
    )
    con.print(tbl)


def render_regression_report(reg: RegressionReport, console: Console | None = None) -> None:
    """Prints a color-coded regression diff table comparing the run against a saved baseline."""
    con = console or Console()
    tbl = Table(
        title=(
            f"Regression Diff vs Baseline '{reg.baseline_name}' "
            f"({reg.baseline_run_id} -> {reg.current_run_id})"
        )
    )
    tbl.add_column("Task ID", style="bold")
    tbl.add_column("Verdict", justify="center")
    tbl.add_column("Baseline Cost", justify="right")
    tbl.add_column("Current Cost", justify="right")
    tbl.add_column("Details")

    style_map = {
        "REGRESSION": "[bold red]REGRESSION[/bold red]",
        "FIXED": "[bold green]FIXED[/bold green]",
        "COST_SPIKE": "[bold yellow]COST SPIKE[/bold yellow]",
        "STABLE": "[dim]STABLE[/dim]",
        "NEW": "[cyan]NEW[/cyan]",
    }
    for d in reg.diffs:
        base_c = f"${d.baseline_cost_usd:.6f}" if d.baseline_cost_usd is not None else "-"
        tbl.add_row(
            d.task_id,
            style_map.get(d.status, d.status),
            base_c,
            f"${d.current_cost_usd:.6f}",
            d.details,
        )
    con.print(tbl)


def render_replay_report(
    telemetry: SessionTelemetry,
    events: list[SessionEvent],
    console: Console | None = None,
) -> None:
    """Renders an Event Sourcing JSONL replay timeline and telemetry summary in the terminal."""
    con = console or Console()
    summary = (
        f"[bold]Session:[/bold] {telemetry.session_id}   "
        f"[bold]Final State:[/bold] {telemetry.final_state}   "
        f"[bold]Events:[/bold] {telemetry.total_events}\n"
        f"[bold]Turns:[/bold] {telemetry.turns}   "
        f"[bold]Tokens:[/bold] in={telemetry.tokens_in}, out={telemetry.tokens_out}, "
        f"cache={telemetry.cache_read_tokens} ({telemetry.cache_hit_rate:.1f}%)   "
        f"[bold]Cost:[/bold] ${telemetry.cost_usd:.6f}\n"
        f"[bold]Routing:[/bold] {' -> '.join(telemetry.model_sequence) or '-'}"
    )
    con.print(Panel(summary, title="JSONL SESSION REPLAY", border_style="cyan"))

    tbl = Table(title="Event Timeline")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Turn", justify="right")
    tbl.add_column("Event Type", style="bold")
    tbl.add_column("Summary")

    for idx, evt in enumerate(events, start=1):
        etype = str(evt.get("type", "unknown"))
        turn = str(evt.get("turn", "-"))
        if etype == "state_change":
            detail = f"{evt.get('from')} -> {evt.get('to')}"
        elif etype == "user_message":
            detail = str(evt.get("text", ""))[:100]
        elif etype == "model_stream":
            detail = (
                f"{evt.get('model')} | in={evt.get('tokensIn')} out={evt.get('tokensOut')} "
                f"cost=${float(evt.get('costUsd', 0.0)):.6f}"
            )
        elif etype == "tool_use":
            detail = f"{evt.get('tool')}({str(evt.get('input', {}))[:80]})"
        elif etype == "tool_result":
            status = "ERR" if evt.get("isError") else "OK"
            detail = f"{evt.get('tool')} [{status}, {evt.get('durationMs', 0)}ms]"
        elif etype == "validation":
            detail = f"[{evt.get('gate')}] {str(evt.get('verdict', '')).upper()} — {evt.get('details') or 'ok'}"
        elif etype == "escalation":
            detail = f"L{evt.get('level')} ({evt.get('from')} -> {evt.get('to')}): {str(evt.get('trigger', ''))[:70]}"
        elif etype == "context_compacted":
            detail = (
                f"{evt.get('tokensBefore', 0)} -> {evt.get('tokensAfter', 0)} tok "
                f"(saved {evt.get('savedTokens', 0)})"
            )
        elif etype == "circuit_breaker":
            detail = f"HALT ({evt.get('reason')}): {evt.get('details') or ''}"
        else:
            detail = str(evt)[:90]
        tbl.add_row(str(idx), turn, etype, detail)
    con.print(tbl)
