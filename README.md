<div align="center">

```text
   _____ __    ___    ____  __________  ______
  / ___// /   /   |  / __ \/ ____/ __ \/_  __/
  \__ \/ /   / /| | / /_/ / /   / /_/ / / /   
 ___/ / /___/ ___ |/ ____/ /___/ _, _/ / /    
/____/_____/_/  |_/_/    \____/_/ |_| /_/     
             ─── CODING AGENT ───
```

# SlapCRT (`slapcrt`)

**A Python coding agent harness with a terminal UI that verifies changes with real tests, escalates from cheap to frontier models only when stuck, and enforces strict budget and safety limits.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Textual TUI](https://img.shields.io/badge/TUI-Textual-ff3b6b)](https://textual.textualize.io/)
[![Pydantic v2](https://img.shields.io/badge/Schemas-Pydantic_v2-E92063)](https://docs.pydantic.dev/)
[![Tested with Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)](#testing--quality)
[![Linted with Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?logo=ruff&logoColor=black)](#testing--quality)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ec4b6.svg)](LICENSE)

[Why SlapCRT?](#why-slapcrt-exists) •
[Core Pillars](#core-pillars) •
[Architecture](#architecture) •
[Evals & Observability](#evals--observability) •
[Quick Start](#quick-start) •
[Commands](#cli--slash-commands)

<br/>
<img width="1891" height="966" alt="image" src="https://github.com/user-attachments/assets/ad8bfa9d-20e1-42ba-b2c8-441080bb0927" />

</div>

---

## Why SlapCRT Exists

LLM coding agents frequently run into predictable failure modes:
- **False Completions:** Claiming a task is done while tests are still failing or truncating files with placeholders.
- **Unnecessary Frontier Spend:** Using expensive reasoning models for routine file reads and simple edits.
- **Runaway Loops:** Repeating failing tool calls indefinitely until budget or workspace state is damaged.

SlapCRT addresses these with **one auditable ReAct loop**, deterministic verification after every step, and hard safety limits enforced in Python outside the prompt.

---

## Core Pillars

### 1. The Slap — Cheap-to-Frontier Escalation (`EscalationEngine` + `ModelRouter`)
Every task starts on your configured **cheap** tier (`L0`). Whenever verification fails, the harness escalates step by step:
- **`L0`:** Configured `cheap` model at baseline temperature.
- **`L1`:** Injects a strict corrective system prompt forbidding guessing or placeholders.
- **`L2`:** Raises temperature and reasoning effort to break out of repetitive errors.
- **`L3`:** Routes that stuck step to your configured `frontier` model.
- **Auto-Reset & Partial Progress:** Automatically drops back to `L0` once verification passes (or via `/reset`). When tests show measurable progress between turns, the harness sends compact failure deltas and holds the current tier instead of escalating prematurely.

### 2. Deterministic Validation Gates (`ValidationGate`)
- **Post-Tool Gate:** Verifies modified files exist on disk, are non-empty, and rejects lazy `"..."` overwrites.
- **Completion Gate:** Blocks `COMPLETED` until required files exist, optional JSON schemas validate, any explicit multi-step plan (`update_plan`) has all steps marked `done`/`skipped`, and your configured test command (`--test-cmd`) exits cleanly.

### 3. Safety, Approval Modes & Background Processes
- **Approval Modes (`--mode` / `/mode`):** Switch between `guarded` (ask before every edit/shell action), `auto` (auto-allow workspace edits & tests, ask for risky/background actions), and `overdrive` (auto-allow workspace actions while keeping `critical_deny` active). Decision cards support `[Y]` Approve Once, `[A]` Always in Session, and `[N]` Reject.
- **Background Processes (`bg_start` / `bg_logs` / `bg_stop`):** Manage long-running dev servers or watchers with bounded log buffers and automatic cleanup on `ESC` / halt or session exit.
- **Budget, Loops & Git Checkpoints:** Enforces per-run and daily USD caps (`--budget`), halts on repeated tool-call loops, blocks destructive POSIX/PowerShell commands, and creates Git checkpoints before halting.

---

## Architecture

`slapcrt.core` is completely decoupled from `Textual` and `Rich`, allowing the same engine to drive the interactive TUI, headless CI runs (`-p`), and automated evaluation suites.

```mermaid
flowchart TD
    User["Developer (Textual TUI or Headless CLI)"] --> Client["HarnessClient (Snapshot & Event Bridge)"]
    Client --> Loop["AgentLoop (Single ReAct Loop)"]

    subgraph Core["slapcrt.core (UI-Agnostic Engine)"]
        Loop --> Session["SessionController (Strict FSM)"]
        Loop --> Budget["BudgetGuard & LoopDetector"]
        Loop --> Router["ModelRouter & EscalationEngine (L0 -> L3 -> L0)"]
        Loop --> Context["ContextManager & MemoryStore"]
        Loop --> Gate["ValidationGate (Disk, JSON & Test Runner)"]
        Session --> Persist["EventLog (JSONL) + SQLite + GitCheckpointer"]
    end

    subgraph Providers["slapcrt.providers (Async httpx SSE)"]
        Router --> Prov["Anthropic | OpenAI | OpenAI-Compatible / Local | MockProvider"]
    end

    subgraph Toolkit["slapcrt.toolkit (Sandboxed Execution)"]
        Loop --> Exec["ToolExecutor (Parallel Reads + Sequential Mutations)"]
        Exec --> Policy["PolicyEngine (POSIX & PowerShell Guardrails)"]
        Policy --> Tools["Built-in Tools | SKILL.md Loader | MCP Bridge | Shell Hooks"]
    end
```

---

## Evals & Observability

`slapcrt.evals` provides tooling to audit sessions, compare routing strategies, and catch regressions:
- **Event Sourcing Replay (`eval replay`):** Replays any recorded `.jsonl` session log step by step with per-model token, prompt-cache, latency, and USD cost attribution.
- **A/B & Live Benchmarking (`--ab`, `--live`):** Runs isolated coding and guardrail tasks to compare `ladder` (`L0 → L3 → L0`) against `frontier-only` under a suite-wide USD budget cap (`--max-budget`).
- **Baseline Regression Detection (`--baseline`):** Saves named baselines in SQLite and flags `PASS → FAIL` regressions or cost spikes.
- **Failure Capture (`eval capture`):** Converts a failed `.jsonl` session log into a reusable regression task fixture.
- **Interactive HTML Report (`--html`):** Exports a self-contained dark-mode HTML dashboard with KPI summaries and expandable per-task JSONL timelines.

---

## Quick Start

```bash
git clone https://github.com/<your-username>/slapcrt.git
cd slapcrt

python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

```bash
# Configure your BYOK provider (stored outside Git at ~/.config/slapcrt/providers.json)
python slapcrt.py auth

# Launch the interactive Textual TUI
python slapcrt.py

# Or run a single task headlessly with a test gate and budget cap
python slapcrt.py -p "Fix failing edge case in parser.py" --test-cmd "pytest -q" --budget 1.50
```

---

## CLI & Slash Commands

### CLI

| Command / Flag | Description |
| :--- | :--- |
| `slapcrt auth` / `slapcrt init` | Interactive masked BYOK setup wizard |
| `slapcrt eval [--live] [--ab] [--html <file>]` | Run evaluation suite, A/B comparison, or export HTML report |
| `slapcrt eval --baseline <name>` | Compare against a saved baseline and fail on regressions |
| `slapcrt eval replay <session.jsonl>` | Replay a recorded JSONL session with per-model telemetry |
| `slapcrt eval capture <session.jsonl>` | Convert a failed JSONL session into a regression task fixture |
| `-p, --prompt "<task>"` | Run a single prompt headlessly and exit |
| `--test-cmd "<cmd>"` | Require `<cmd>` to pass before allowing completion |
| `--json` | Require valid JSON final output |
| `--budget <usd>` | Hard per-session USD spend limit |
| `--mode <id>` | Approval mode: `guarded` (`review`), `auto`, or `overdrive` (`turbo`) |
| `--theme <id>` / `--mascot <id>` | Select TUI theme (`obsidian-amber`, `cyber-neon`, `clean-slate`) or mascot (`crt`, `octo`) |
| `--resume <session_id>` | Replay JSONL event log and restore Git checkpoint |
| `--mock` / `--demo` | Run offline with deterministic `MockProvider` |

### TUI Slash Commands

| Command | Action |
| :--- | :--- |
| `/slap [0\|1\|2\|3\|reset]` | Manually escalate tier or reset to `L0` |
| `/reset` | Drop back to `L0` (`cheap`) and clear the slap banner |
| `/mode [guarded\|auto\|overdrive]` | Switch action approval mode (`review` and `turbo` aliases supported) |
| `/run [cmd]` or `!<cmd>` | Run a command or the last created/edited file directly |
| `/gates [json \| test <cmd> \| off]` | Inspect or configure `ValidationGate` rules |
| `/ladder` / `/budget [usd]` | Inspect active routing ladder or update USD cap |
| `/connect ...` | Hot-swap and save BYOK credentials without logging secrets |
| `/mascot [crt\|octo]` / `/themes [id]` | Switch mascot or color theme |
| `/halt [reason]` (or `ESC`) | Trip the Circuit Breaker, create a Git checkpoint, and halt |

---

## Repository Layout

```text
slapcrt/
├── slapcrt.py                  # Convenience launcher
├── pyproject.toml              # Package, Ruff & Pytest configuration
├── src/slapcrt/
│   ├── core/                   # UI-agnostic ReAct loop, FSM, escalation, gates, memory & persistence
│   ├── providers/              # Async httpx SSE adapters (Anthropic, OpenAI, Local, MockProvider)
│   ├── toolkit/                # Concurrent ToolExecutor, PolicyEngine, sandbox, skills & MCP bridge
│   ├── tui/                    # Textual cockpit, pixel-art mascots, themes & slash commands
│   ├── evals/                  # A/B runner, JSONL replay, SQLite store, regressions & HTML report
│   └── cli/                    # CLI entrypoint, BYOK auth wizard & runtime wiring
└── tests/                      # Pytest unit, integration, UI & eval test suite
```

---

## Testing & Quality

```bash
pytest -v
ruff check slapcrt.py src tests
```

---

## License

Released under the [MIT License](LICENSE).
