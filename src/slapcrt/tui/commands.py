"""
Module `slapcrt.tui.commands` — handling of all slash commands in the TUI.

Supported commands:
- `/slap [1|2|3]`          — percussive maintenance slap (escalate rigor / switch to frontier + animation),
- `/halt`                  — immediate Circuit Breaker safety cut-off + Git commit,
- `/connect [...]`         — securely connect and save a BYOK API key (never written to logs!),
- `/gates [json|test|off]` — view and edit the deterministic gates (`ValidationGate`),
- `/ladder`                — view the active `cheap -> frontier` escalation ladder,
- `/themes [id]`           — change the TUI color theme,
- `/mascot [crt|octo]`     — change the animated mascot (`Retro CRT` / `Octo-Coder`),
- `/budget [usd]`          — view costs and change the per-session USD limit,
- `/help`                  — command cheat sheet.
"""

from __future__ import annotations

from .client import ConnectProviderInput, HarnessClient
from .mascots import MASCOTS
from .skins import SLAP_THEMES


async def handle_slash_command(raw_input: str, client: HarnessClient) -> bool:
    """Returns `True` if the input was a slash command (`/`) or shell prefix (`!`) and was handled."""
    trimmed = raw_input.strip()
    if trimmed.startswith("!"):
        await client.run_shell_command(trimmed[1:].strip())
        return True

    if not trimmed.startswith("/"):
        return False

    parts_all = trimmed.split(maxsplit=1)
    cmd = parts_all[0].lower()
    arg_str = parts_all[1].strip() if len(parts_all) > 1 else ""

    if cmd == "/slap":
        if arg_str.lower() in ("0", "reset", "down", "cheap", "off"):
            from_m, to_m = client.reset_escalation()
            client.add_system_message(
                "Model Reset → L0",
                f"Switched back to base model: {from_m} → {to_m} (Slap L0).",
            )
            return True
        lvl: int | None = None
        if arg_str:
            try:
                lvl = int(arg_str)
            except ValueError:
                lvl = None
        client.trigger_manual_slap(lvl)
        return True

    if cmd in ("/reset", "/cooldown"):
        from_m, to_m = client.reset_escalation()
        client.add_system_message(
            "Model Reset → L0",
            f"Switched back to base model: {from_m} → {to_m} (Slap L0).",
        )
        return True

    if cmd == "/run":
        await client.run_shell_command(arg_str or None)
        return True

    if cmd == "/context":
        if arg_str.lower() == "compact":
            before_t, after_t = await client.compact_context_now()
            saved = max(0, before_t - after_t)
            if saved == 0:
                client.add_system_message(
                    "Context Compaction",
                    f"History is already compact ({before_t:,} est. tokens).",
                )
            return True

        bd = client.get_context_breakdown()
        unlocked = ", ".join(bd.unlocked_tools) if bd.unlocked_tools else "(none)"
        client.add_system_message(
            "Context Window Budget (/context [compact])",
            "\n".join(
                [
                    f"- System Prompt  : ~{bd.system_tokens:,} tok",
                    f"- Memory Index   : ~{bd.memory_tokens:,} tok",
                    f"- Tool Schemas   : ~{bd.tools_tokens:,} tok",
                    f"- Message History: ~{bd.history_tokens:,} tok",
                    f"- Total Estimated: ~{bd.total_tokens:,} / {bd.threshold_tokens:,} tok (compactions: {bd.compaction_count})",
                    f"- Unlocked Tools : {unlocked}",
                ]
            ),
        )
        return True

    if cmd == "/mode":
        aliases = {"review": "guarded", "manual": "guarded", "turbo": "overdrive", "yolo": "overdrive"}
        if not arg_str:
            cur = client.get_snapshot().approval_mode
            client.add_system_message(
                f"Approval Mode (current: {cur})",
                "\n".join(
                    [
                        "- guarded   : Ask [Y/A/N] before file edits, shell commands, background processes, and git mutations",
                        "- auto      : Auto-allow workspace edits & tests; ask before background processes, git commit, and risky/network commands",
                        "- overdrive : Auto-allow all workspace actions (critical_deny guardrails remain active!)",
                    ]
                ),
            )
            return True
        target_mode = aliases.get(arg_str.lower(), arg_str.lower())
        if target_mode in ("guarded", "auto", "overdrive"):
            if client.set_approval_mode(target_mode):  # type: ignore[arg-type]
                client.add_system_message(
                    "Approval Mode Updated", f'Switched approval mode to "{target_mode}".'
                )
            else:
                client.add_system_message(
                    "Policy Unavailable", "No PolicyEngine attached to this session.", is_error=True
                )
        else:
            client.add_system_message(
                "Unknown Mode",
                f'Mode "{arg_str}" not found. Available: guarded, auto, overdrive',
                is_error=True,
            )
        return True

    if cmd in ("/halt", "/stop"):
        await client.trigger_halt(arg_str or "Manual /halt invoked")
        return True

    if cmd == "/mascot":
        if not arg_str:
            current = client.get_snapshot().mascot.id
            lines = [
                f"- {m.id}{' (active)' if m.id == current else ''}: {m.name} — {m.tagline}"
                for m in MASCOTS.values()
            ]
            client.add_system_message("Available Mascots (/mascot <id>)", "\n".join(lines))
            return True
        if client.set_mascot(arg_str.lower()):
            active = client.get_snapshot().mascot
            client.add_system_message(
                "Mascot Updated", f'Switched mascot to "{active.name}" ({active.id}).'
            )
        else:
            client.add_system_message(
                "Unknown Mascot",
                f'Mascot "{arg_str}" not found. Available: {", ".join(MASCOTS.keys())}',
                is_error=True,
            )
        return True

    if cmd in ("/themes", "/theme"):
        if not arg_str:
            lines = [f"- {s.id}: {s.label} ({s.tagline})" for s in SLAP_THEMES.values()]
            client.add_system_message("Available Themes (/themes <id>)", "\n".join(lines))
            return True
        if client.set_theme(arg_str):
            client.add_system_message("Theme Updated", f'Switched theme to "{arg_str}".')
        else:
            client.add_system_message(
                "Unknown Theme",
                f'Theme "{arg_str}" not found. Available: {", ".join(SLAP_THEMES.keys())}',
                is_error=True,
            )
        return True

    if cmd == "/ladder":
        pol = client.get_escalation_engine().policy_config
        lvl_now = client.get_escalation_engine().level
        client.add_system_message(
            f"Slap Escalation Ladder (current: L{lvl_now})",
            "\n".join(
                [
                    f"L0: {pol.cheap.provider_id}/{pol.cheap.model} (temp={pol.default_temperature})",
                    "L1: + Strict Percussive Maintenance System Prompt",
                    f"L2: + High Reasoning / temp={pol.level2_temperature}",
                    f"L3: Escalate to Frontier -> {pol.frontier.provider_id}/{pol.frontier.model}",
                ]
            ),
        )
        return True

    if cmd == "/gates":
        gate = client.get_validation_gate()
        if arg_str == "json":
            nxt = not gate.get_rules().require_json_output
            gate.update_rules(require_json_output=nxt)
            client.add_system_message(
                "Gates Updated",
                f"requireJsonOutput is now {'ENABLED' if nxt else 'DISABLED'}.",
            )
            return True
        if arg_str.startswith("test "):
            tcmd = arg_str[5:].strip()
            gate.update_rules(completion_test_command=tcmd or None)
            client.add_system_message("Gates Updated", f"completionTestCommand set to: {tcmd}")
            return True
        if arg_str == "off":
            gate.update_rules(require_json_output=False, completion_test_command=None)
            client.add_system_message("Gates Updated", "Completion validation gates cleared.")
            return True

        r = gate.get_rules()
        req_files = ", ".join(r.required_files) if r.required_files else "(none)"
        client.add_system_message(
            "Active Validation Gates (/gates [json | test <cmd> | off])",
            "\n".join(
                [
                    f"- verifyFilesOnDisk: {bool(r.verify_files_on_disk)}",
                    f"- requireJsonOutput: {bool(r.require_json_output)}",
                    f"- completionTestCommand: {r.completion_test_command or '(none)'}",
                    f"- requiredFiles: {req_files}",
                ]
            ),
        )
        return True

    if cmd == "/budget":
        limits = client.get_budget_limits()
        snap = client.get_snapshot()
        if arg_str:
            try:
                parsed_val = float(arg_str)
                if parsed_val > 0:
                    limits.max_cost_usd = parsed_val
                    client.add_system_message(
                        "Budget Updated", f"Run maxCostUsd set to ${parsed_val:.2f}"
                    )
                    return True
            except ValueError:
                pass

        turns_cap = f" / {limits.max_turns}" if limits.max_turns else ""
        run_cap = f" / ${limits.max_cost_usd:.2f}" if limits.max_cost_usd else ""
        daily_cap = f"${limits.daily_cap_usd:.2f}" if limits.daily_cap_usd else "(unlimited)"
        total_tok = snap.usage.tokens_in + snap.usage.tokens_out
        client.add_system_message(
            "Session Budget (/budget <max_usd>)",
            "\n".join(
                [
                    f"- Turns: {snap.usage.turns}{turns_cap}",
                    f"- Tokens: {total_tok} (in={snap.usage.tokens_in}, out={snap.usage.tokens_out})",
                    f"- Run Spend: ${snap.usage.cost_usd:.5f}{run_cap}",
                    f"- Daily Cap: {daily_cap}",
                ]
            ),
        )
        return True

    if cmd == "/connect":
        if not arg_str:
            pol = client.get_escalation_engine().policy_config
            client.add_system_message(
                "BYOK Provider Setup (/connect)",
                "\n".join(
                    [
                        f"Active ladder: {pol.cheap.provider_id}/{pol.cheap.model} -> {pol.frontier.provider_id}/{pol.frontier.model}",
                        "",
                        "Quick connect (saved to ~/.config/slapcrt/providers.json, never logged):",
                        "  /connect anthropic <apiKey> [cheapModel] [frontierModel]",
                        "  /connect openai <apiKey> [cheapModel] [frontierModel]",
                        "  /connect custom <baseUrl> <apiKey> [cheapModel] [frontierModel]",
                        "",
                        "For interactive masked setup, run `python slapcrt.py auth` in your terminal.",
                    ]
                ),
            )
            return True

        tokens = [t for t in arg_str.split() if t]
        mode = tokens[0].lower() if tokens else ""

        if mode in ("anthropic", "openai"):
            if len(tokens) < 2:
                client.add_system_message(
                    "Missing API Key",
                    f"Usage: /connect {mode} <apiKey> [cheapModel] [frontierModel]",
                    is_error=True,
                )
                return True
            res = await client.connect_provider(
                ConnectProviderInput(
                    kind=mode,  # type: ignore[arg-type]
                    provider_id=mode,
                    api_key=tokens[1],
                    cheap_model=tokens[2] if len(tokens) > 2 else None,
                    frontier_model=tokens[3] if len(tokens) > 3 else None,
                )
            )
            client.add_system_message(
                "Provider Connected" if res.ok else "Connection Error",
                res.summary,
                is_error=(not res.ok),
            )
            return True

        if mode in ("custom", "openai-compatible", "cheaper"):
            if len(tokens) < 3:
                client.add_system_message(
                    "Missing Arguments",
                    "Usage: /connect custom <baseUrl> <apiKey> [cheapModel] [frontierModel]",
                    is_error=True,
                )
                return True
            res = await client.connect_provider(
                ConnectProviderInput(
                    kind="openai-compatible",
                    provider_id="cheaper" if mode == "cheaper" else "custom",
                    base_url=tokens[1],
                    api_key=tokens[2],
                    cheap_model=tokens[3] if len(tokens) > 3 else None,
                    frontier_model=tokens[4] if len(tokens) > 4 else None,
                )
            )
            client.add_system_message(
                "Provider Connected" if res.ok else "Connection Error",
                res.summary,
                is_error=(not res.ok),
            )
            return True

        client.add_system_message(
            "Invalid /connect Syntax",
            "Use `/connect anthropic <key>`, `/connect openai <key>`, or `/connect custom <baseUrl> <key> [cheap] [frontier]`.",
            is_error=True,
        )
        return True

    if cmd == "/help":
        client.add_system_message(
            "SlapCRT Commands",
            "\n".join(
                [
                    "/slap [0|1|2|3|reset]     - Escalate model/rigor or return to L0 cheap model",
                    "/reset                    - Immediately drop back to L0 (base/cheap model)",
                    "/mode [guarded|auto|overdrive] - Switch action approval mode",
                    "/context [compact]        - Inspect context token budget or compact history",
                    "/run [cmd]  or  !<cmd>    - Run a command or the last created file directly",
                    "/halt                     - Emergency circuit breaker + git checkpoint",
                    "/connect [...]            - Configure & save BYOK API key (never logged)",
                    "/gates [json|test|off]    - View or configure deterministic ValidationGate",
                    "/ladder                   - Inspect BYOK model escalation ladder",
                    "/themes [id]              - List or switch TUI color theme",
                    "/mascot [crt|octo]        - List or switch animated TUI mascot",
                    "/budget [usd]             - Inspect or set run USD budget cap",
                ]
            ),
        )
        return True

    client.add_system_message(
        "Unknown Command",
        f'Unrecognized command "{cmd}". Type /help for available commands.',
        is_error=True,
    )
    return True
