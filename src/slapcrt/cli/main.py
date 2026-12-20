"""
Module `slapcrt.cli.main` — the main entry point of the `slapcrt` CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .. import CORE_VERSION
from ..core.persistence import GitCheckpointer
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
    return parser


async def run_cli(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv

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

    try:
        runtime = create_slapcrt_runtime(
            cwd=cwd,
            mock_mode=args.mock,
            theme_id=args.theme,
            mascot_id=args.mascot,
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
