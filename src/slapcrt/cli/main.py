"""
Module `slapcrt.cli.main` — the main entry point of the `slapcrt` CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .. import CORE_VERSION
from ..core.persistence import GitCheckpointer
from ..evals import (
    EvalRunner,
    EvalStore,
    RegressionDetector,
    TrajectoryAnalyzer,
    build_builtin_eval_tasks,
    capture_session_to_task,
    generate_html_report,
    render_ab_report,
    render_regression_report,
    render_replay_report,
    render_run_report,
)
from ..tui import handle_slash_command, launch_slapcrt_tui
from .auth import run_auth_wizard
from .runtime import create_slapcrt_runtime, run_offline_demo_session


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slapcrt",
        description=f"SlapCRT — Percussive maintenance for AI coding agents (v{CORE_VERSION})",
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        choices=["auth", "init"],
        help="Optional subcommand (`auth` or `init` launches interactive BYOK setup wizard)",
    )
    parser.add_argument("-v", "--version", action="store_true", help="Print version")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic MockProvider instead of real network APIs",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run full offline E2E demonstration (fail -> slap escalation -> fix -> cheap reset)",
    )
    parser.add_argument("-p", "--prompt", type=str, help="Run a single task headlessly and exit")
    parser.add_argument(
        "--resume",
        type=str,
        dest="resume_id",
        help="Replay JSONL event log and restore Git checkpoint",
    )
    parser.add_argument("--budget", type=float, default=5.0, help="Hard per-run USD cap")
    parser.add_argument(
        "--test-cmd",
        type=str,
        dest="test_cmd",
        help="Validation gate: shell test command required to pass before completion",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Validation gate: require valid JSON final output",
    )
    parser.add_argument(
        "--theme",
        "--skin",
        type=str,
        dest="theme",
        help="TUI color theme: obsidian-amber | cyber-neon | clean-slate",
    )
    parser.add_argument(
        "--mascot",
        type=str,
        help="TUI mascot: crt | octo",
    )
    parser.add_argument(
        "--mode",
        choices=["guarded", "auto", "overdrive", "review", "turbo"],
        default="auto",
        help="Action approval mode: guarded (review) | auto | overdrive (turbo)",
    )
    return parser


def _build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slapcrt eval",
        description="SlapCRT Evaluation Suite, A/B Cost Benchmarking, Regression Detection & JSONL Replay",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=["run", "replay", "capture", "history"],
        help="Sub-action: run (default), replay <jsonl>, capture <jsonl>, or history",
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Path to a .jsonl event log (for replay/capture)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Run deterministic offline MockProvider suite ($0.00, ~3s)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Run against real configured BYOK models (enforces --max-budget)",
    )
    parser.add_argument(
        "--ab",
        action="store_true",
        help="Run A/B comparison: Slap Ladder (L0->L3) vs Frontier-Only",
    )
    parser.add_argument(
        "--strategy",
        choices=["ladder", "frontier-only", "cheap-only"],
        default="ladder",
        help="Routing strategy for single-mode evaluation (default: ladder)",
    )
    parser.add_argument(
        "--category",
        choices=["all", "coding", "reliability"],
        default="all",
        help="Filter benchmark tasks by category",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        help="Compare run against a saved named baseline and fail on regressions",
    )
    parser.add_argument(
        "--save-baseline",
        type=str,
        dest="save_baseline",
        help="Save this run as a named baseline in .slapcrt/evals/evals.sqlite",
    )
    parser.add_argument(
        "--html",
        type=str,
        dest="html_path",
        help="Export self-contained interactive HTML report to the given path",
    )
    parser.add_argument(
        "--max-budget",
        type=float,
        default=2.0,
        dest="max_budget",
        help="Hard USD budget cap across the entire --live eval suite (default: 2.00)",
    )
    return parser


async def _run_eval_cli(eval_argv: list[str]) -> int:
    parser = _build_eval_parser()
    args = parser.parse_args(eval_argv)
    evals_dir = Path(os.getcwd()) / ".slapcrt" / "evals"

    if args.action == "replay":
        if not args.target:
            print("Usage: slapcrt eval replay <path-to-session.jsonl>", file=sys.stderr)
            return 1
        telemetry, events = TrajectoryAnalyzer.from_jsonl_file(args.target)
        render_replay_report(telemetry, events)
        return 0

    if args.action == "capture":
        if not args.target:
            print("Usage: slapcrt eval capture <path-to-session.jsonl>", file=sys.stderr)
            return 1
        out_path = capture_session_to_task(args.target, evals_dir / "captured_tasks")
        print(f"Captured regression task saved to: {out_path}")
        return 0

    store = EvalStore(evals_dir)
    try:
        if args.action == "history":
            runs = store.list_runs(limit=15)
            if not runs:
                print("No evaluation runs recorded yet.")
                return 0
            for r in runs:
                print(
                    f"{r['run_id']} | mode={r['mode']} | strategy={r['strategy']} | "
                    f"pass={r['passed_tasks']}/{r['total_tasks']} ({r['pass_rate']:.1f}%) | "
                    f"cost=${r['total_cost_usd']:.6f} | turns={r['total_turns']}"
                )
            return 0

        mock_mode = not args.live
        tasks = build_builtin_eval_tasks()
        if args.category != "all":
            tasks = [t for t in tasks if t.category == args.category]

        runner = EvalRunner(
            output_dir=evals_dir,
            mock_mode=mock_mode,
            max_suite_budget_usd=args.max_budget,
        )

        ab_report = None
        if args.ab:
            ab_report = await runner.run_ab_benchmark(tasks=tasks)
            primary_report = ab_report.ladder
            store.save_run(ab_report.frontier)
            store.save_run(primary_report, baseline_name=args.save_baseline)
            render_run_report(primary_report)
            render_ab_report(ab_report)
        else:
            primary_report = await runner.run_suite(tasks=tasks, strategy=args.strategy)
            store.save_run(primary_report, baseline_name=args.save_baseline)
            render_run_report(primary_report)

        if args.save_baseline:
            print(f"Saved baseline '{args.save_baseline}' ({primary_report.run_id}).")

        reg_report = None
        if args.baseline:
            base_dict = store.get_baseline(args.baseline)
            if base_dict is None:
                print(
                    f"Baseline '{args.baseline}' not found. Run with --save-baseline {args.baseline} first.",
                    file=sys.stderr,
                )
                return 1
            reg_report = RegressionDetector().compare(args.baseline, base_dict, primary_report)
            render_regression_report(reg_report)

        if args.html_path:
            out_html = generate_html_report(
                primary_report,
                args.html_path,
                ab_report=ab_report,
                regression_report=reg_report,
            )
            print(f"Interactive HTML report written to: {out_html}")

        if reg_report is not None and reg_report.has_regressions:
            return 1
        return 0 if primary_report.passed_tasks == primary_report.total_tasks else 1
    finally:
        store.close()


async def run_cli(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv

    if raw_args and raw_args[0] == "eval":
        return await _run_eval_cli(raw_args[1:])

    if "-v" in raw_args or "--version" in raw_args:
        print(f"slapcrt v{CORE_VERSION}")
        return 0

    parser = _build_parser()
    args = parser.parse_args(raw_args)

    if args.subcommand in ("auth", "init"):
        return await run_auth_wizard()

    if args.demo or (
        args.mock and not args.prompt and not args.resume_id and not sys.stdout.isatty()
    ):
        res = await run_offline_demo_session()
        outcome = res["outcome"]
        print("=== SLAPCRT OFFLINE E2E SESSION REPORT ===")
        print(f"State          : {outcome.state}")
        print(f"Turns          : {outcome.turns}")
        print(f"Model Routing  : {' -> '.join(res['models_used'])}")
        print(
            f"Tokens & Cost  : in={outcome.usage.tokens_in}, out={outcome.usage.tokens_out}, "
            f"cost=${outcome.usage.cost_usd:.6f}"
        )
        print(f"JSONL Events   : {', '.join(res['event_types'])}")
        print(f"Event Log File : {res['event_log_path']}")
        print(f"Final Response : {outcome.final_text}")
        return 0 if outcome.state == "COMPLETED" else 1

    cwd = os.getcwd()

    if args.resume_id:
        runtime = create_slapcrt_runtime(cwd=cwd, mock_mode=args.mock, theme_id=args.theme)
        try:
            saved = runtime.repository.get_session(args.resume_id)
            events = runtime.event_log.replay(args.resume_id)
            if saved is None and not events:
                print(
                    f'Session "{args.resume_id}" not found in {runtime.data_dir}',
                    file=sys.stderr,
                )
                return 1
            if saved and saved.checkpoint_sha:
                cp = GitCheckpointer(cwd)
                await cp.restore_checkpoint(saved.checkpoint_sha)
                print(f"Restored Git checkpoint: {saved.checkpoint_sha}")
            last_state = saved.state if saved else "unknown"
            print(
                f"Replayed {len(events)} events for session {args.resume_id} (last state: {last_state})"
            )
            return 0
        finally:
            runtime.close()

    mode_aliases = {"review": "guarded", "turbo": "overdrive"}
    resolved_mode = mode_aliases.get(args.mode, args.mode)

    try:
        runtime = create_slapcrt_runtime(
            cwd=cwd,
            mock_mode=args.mock,
            theme_id=args.theme,
            mascot_id=args.mascot,
            approval_mode=resolved_mode,  # type: ignore[arg-type]
            max_cost_usd=args.budget,
            completion_test_command=args.test_cmd,
            require_json_output=args.json,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        if args.prompt:
            if args.prompt.startswith(("/", "!")):
                await handle_slash_command(args.prompt, runtime.client)
                feed = runtime.client.get_snapshot().feed
                if feed:
                    print(f"{feed[-1].title}\n{feed[-1].body}")
                return 0

            outcome = await runtime.client.run_prompt(args.prompt)
            if outcome is None:
                return 1
            print(outcome.final_text)
            print(
                f"\n[slapcrt] state={outcome.state} turns={outcome.turns} cost=${outcome.usage.cost_usd:.6f}"
            )
            return 0 if outcome.state == "COMPLETED" else 1

        await launch_slapcrt_tui(runtime.client)
        return 0
    finally:
        runtime.close()


def main_entry() -> None:
    try:
        code = asyncio.run(run_cli())
    except KeyboardInterrupt:
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main_entry()
