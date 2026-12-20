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
[![Textual TUI](https://img.shields.io/badge/TUI-Textual_8-ff3b6b)](https://textual.textualize.io/)
[![Pydantic v2](https://img.shields.io/badge/Schemas-Pydantic_v2-E92063)](https://docs.pydantic.dev/)
[![Tested with Pytest](https://img.shields.io/badge/Tests-Pytest_14%2F14-0A9EDC?logo=pytest&logoColor=white)](#testing--quality)
[![Linted with Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?logo=ruff&logoColor=black)](#testing--quality)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ec4b6.svg)](LICENSE)

[Why SlapCRT?](#why-slapcrt-exists) •
[Core Pillars](#three-core-engineering-pillars) •
[Architecture](#system-architecture) •
[Quick Start](#quick-start) •
[Terminal UI](#terminal-ui--percussive-maintenance) •
[CLI & Slash Commands](#cli--slash-commands)

<img width="1891" height="966" alt="image" src="https://github.com/user-attachments/assets/ad8bfa9d-20e1-42ba-b2c8-441080bb0927" />



</div>

---

## Why SlapCRT Exists

In the 1990s, when a CRT monitor started drifting into static, a firm open-palm slap on the side of the chassis snapped the picture straight back into focus — **percussive maintenance**.

Modern LLM coding agents suffer from an analogous kind of signal drift:
1. **Silent False Completions:** An agent edits a file with a subtle bug—or replaces 200 lines of working code with `# ... rest of file`—and confidently declares *"All done!"* while the test suite is red.
2. **Frontier Token Waste:** Running 100% of turns (file discovery, boilerplate edits, formatting) on a frontier reasoning model burns 10–20× the budget required when a fast, inexpensive model handles 85% of routine steps cleanly.
3. **Runaway Loops & Unbounded Spend:** Stuck agents repeatedly call the same failing tool (`A → A → A`) or oscillate (`A ↔ B`) until your API balance or working tree is wrecked.
4. **Framework Opacity:** Deeply nested multi-agent DAGs hide control flow, making state transitions, retries, and tool permissions nearly impossible to audit or replay deterministically.

**SlapCRT** solves these problems with an explicit design rule: **one auditable ReAct loop, zero hidden magic, and independent ground-truth verification at every boundary.**

---

## Three Core Engineering Pillars

### 1. The Slap — Cheap-to-Frontier Escalation Ladder (`EscalationEngine` + `ModelRouter`)
Instead of defaulting to an expensive model on Turn 1, SlapCRT starts every task at **Level 0** on your configured `cheap` model (e.g., `claude-3-5-haiku`, `gpt-4o-mini`, `deepseek-v4-flash`, or a local `qwen2.5-coder` instance). Whenever a deterministic check fails, the harness delivers an automatic **percussive slap**:

| Level | Trigger | Harness Action | Cost Profile |
| :---: | :--- | :--- | :--- |
| **`L0`** | Default / Reset | Fast `cheap` model at baseline low temperature (`0.2`) | **`$`** (Lowest) |
| **`L1`** | 1st gate failure | Injects strict `[SLAP PERCUSSIVE MAINTENANCE PROTOCOL ACTIVE]` system prompt banning guessing, apologies, and placeholders | **`$`** |
| **`L2`** | 2nd gate failure | Elevates `temperature` (`0.6+`) and `reasoning_effort="high"` to break out of repetitive local minima | **`$`** |
| **`L3`** | 3rd gate failure | Routes **that single stuck step** to your `frontier` model (e.g., `claude-sonnet-4`, `gpt-4o`, `o3`) | **`$$$`** (Targeted) |
| **`PASS`** | Verification green | **Auto-resets back to `L0` (`cheap`)** on the very next turn | **`$`** (Arbitrage) |

> [!TIP]
> You can also deliver a manual slap at any time inside the TUI with `/slap` (or jump straight to the frontier tier with `/slap 3`).

### 2. Deterministic Validation Gates (`ValidationGate`)
SlapCRT never trusts the model's self-reported status:
- **Post-Tool Disk Gate (`post_tools`):** After every `write_file` or `edit_file`, the harness independently checks the filesystem to confirm the target path exists inside the workspace sandbox, is non-empty (`> 0` bytes), and did not attempt a destructive lazy truncation (`...` / `# existing code` shrinking a file by >50%).
- **Completion Gate (`completion_gate`):** When the model stops emitting tool calls and attempts to finish, the harness blocks the `RUNNING → COMPLETED` transition until:
  - Required output artifacts exist on disk,
  - Optional strict JSON output parses cleanly and contains all `required_json_keys`, and
  - Your configured background test command (`--test-cmd`, e.g., `pytest`) exits with code `0`.
  If any check fails, the stderr output is fed straight back into the loop and **The Slap** escalates by +1 level.

### 3. Hard Circuit Breakers (`BudgetGuard` + `LoopDetector` + `PolicyEngine` + `GitCheckpointer`)
Safety is enforced in deterministic Python code outside the LLM prompt:
- **Spend & Turn Caps:** Hard per-session USD limit (`--budget`), rolling 24-hour USD cap persisted across runs in SQLite, per-session token ceilings, and max turn limits.
- **Loop & Ping-Pong Detection:** Hash-based rolling window over `(tool_name, canonical_json_args)` halts execution immediately on `N` identical consecutive calls or `A → B → A → B` oscillations.
- **Cross-Platform Deny-First `PolicyEngine`:** Evaluates every tool call into `allow`, `ask` (pauses on a live `[Y/N]` Human-in-the-Loop TUI card), `deny`, or `critical_deny`. Blocks path traversal, sensitive secret files, and destructive shell commands across **both POSIX (`/bin/sh`) and Windows PowerShell 5.1** (`rm -rf`, `rmdir /s /q`, `Remove-Item -Recurse -Force`, `Format-Volume`, `git push --force`, `git reset --hard`).
- **Automatic Git Checkpoints:** Before entering the terminal `HALTED` state (via budget cap, loop detection, policy violation, `/halt`, or `ESC`), `GitCheckpointer` snapshots the workspace tree so recovery via `--resume <session_id>` is a single command.

---

## System Architecture

SlapCRT is organized into four strictly decoupled layers under `src/slapcrt/`. Notably, **`slapcrt.core` imports nothing from Textual or Rich**, allowing the exact same engine to power the interactive TUI, headless CI pipelines (`-p`), and deterministic pytest suites.

```mermaid
flowchart TD
    User["Developer (Textual TUI or Headless CLI)"] --> Client["HarnessClient (Reactive Snapshot & Event Bridge)"]
    Client --> Loop["AgentLoop (Single Auditable ReAct Loop)"]

    subgraph Core["slapcrt.core (UI-Agnostic Engine)"]
        Loop --> Session["SessionController (Strict FSM: IDLE → RUNNING → VALIDATING / ESCALATING → COMPLETED / HALTED)"]
        Loop --> Budget["BudgetGuard & LoopDetector (USD / 24h SQLite Caps & Ping-Pong Hashes)"]
        Loop --> Router["ModelRouter & EscalationEngine (The Slap: L0 Cheap → L1 → L2 → L3 Frontier → L0)"]
        Loop --> Context["ContextManager & MemoryStore (Auto-Compaction & Indexed MEMORY.md)"]
        Loop --> Gate["ValidationGate (Disk Verification, JSON Schema & Background Test Runner)"]
        Session --> Persist["EventLog (Append-Only JSONL) + SqliteSessionRepository (WAL) + GitCheckpointer"]
    end

    subgraph Providers["slapcrt.providers (Async httpx SSE)"]
        Router --> Prov["Anthropic (Prompt Caching) | OpenAI | OpenAI-Compatible / Local | MockProvider"]
    end

    subgraph Toolkit["slapcrt.toolkit (Sandboxed Execution)"]
        Loop --> Exec["ToolExecutor (Parallel Read Batches via asyncio.gather + Sibling Abort)"]
        Exec --> Policy["PolicyEngine (POSIX & Windows PowerShell Guardrails + HITL Ask Cards)"]
        Policy --> Tools["Built-in Tools | Progressive SKILL.md Loader | MCP Tool Bridge | Shell Hooks"]
    end
```

### Key Architectural Highlights
- **Concurrency-Partitioned `ToolExecutor`:** Consecutive read-only tool calls (`read_file`, `grep`, `git status/diff/log`, `memory_read`) are automatically grouped and executed concurrently via `asyncio.gather`, while state-mutating tools (`write_file`, `edit_file`, `bash`, `test_runner`) run with exclusive isolation and optional sibling-abort on failure.
- **Event Sourcing + Relational Telemetry:** Every turn appends structured events to `.slapcrt/events/<session_id>.jsonl` for exact replay while indexing per-turn token counts, cache hits, latencies, escalations, and 24h spend in `.slapcrt/slapcrt.sqlite` (SQLite WAL mode).
- **Progressive Context Hygiene:** `MemoryStore` (`MEMORY.md`) and `SkillLoader` (`.slapcrt/skills/*/SKILL.md`) inject only lightweight one-line indexes into the system prompt; full payloads are loaded on demand via tools, and `ContextManager` compacts older tool outputs once token thresholds are crossed without splitting `tool_use` / `tool_result` pairs.
- **Native Windows & POSIX Ergonomics:** Automatically adapts subprocess execution, signal termination, masked secret input, and shell guidance across Linux, macOS, and Windows PowerShell 5.1.

---

## Quick Start

### Prerequisites
- **Python 3.11+**
- **Git** (optional, used by `GitCheckpointer` for automatic safety snapshots)

### Installation

```bash
git clone https://github.com/<your-username>/slapcrt.git
cd slapcrt

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

*(You can also run directly from a source checkout without editable install via `python slapcrt.py`.)*

### 1. Run the 5-Second Offline E2E Demo (Zero API Keys Required)
Watch the entire percussive maintenance lifecycle in an isolated temporary workspace using `MockProvider`:

```bash
python slapcrt.py --mock --demo
```

What happens under the hood:
1. Creates a temporary `buggy.py` (`return a * b`) and `verify.py` (`assert add_nums(2, 3) == 5`).
2. `mock-haiku-cheap` claims *"looks fine to me, 100% done!"* three times — caught each time by `ValidationGate` running `verify.py`.
3. **The Slap** escalates `L0 → L1 (strict prompt) → L2 (high temp/reasoning) → L3 (mock-opus-frontier)`.
4. The frontier model patches `buggy.py` via `edit_file`; `ValidationGate` verifies the file on disk and resets the ladder back to `L0` (`mock-haiku-cheap`).
5. `verify.py` exits `0`, and the session transitions cleanly to `COMPLETED`:

```text
=== SLAPCRT OFFLINE E2E SESSION REPORT ===
State          : COMPLETED
Turns          : 5
Model Routing  : mock-haiku-cheap -> mock-haiku-cheap -> mock-haiku-cheap -> mock-opus-frontier -> mock-haiku-cheap
Tokens & Cost  : in=2200, out=105, cost=$0.002796
Final Response : Fix verified on frontier escalation and returned to cheap model. All checks green.
```

### 2. Configure Your BYOK Provider (`slapcrt auth`)
SlapCRT is **100% Bring-Your-Own-Key** (Anthropic, OpenAI, OpenRouter, Cheaper Inference, Ollama, vLLM, LiteLLM). Credentials are stored outside all Git repositories at `~/.config/slapcrt/providers.json` and masked everywhere in UI feeds and logs:

```bash
python slapcrt.py auth
```

The interactive wizard masks your key input with `*`, probes `GET /models` live to verify connectivity, and lets you pick your `cheap` (`L0–L2`) and `frontier` (`L3`) model pair.

### 3. Launch the Interactive TUI or Run Headlessly

```bash
# Launch full-screen Textual TUI with your configured BYOK provider:
python slapcrt.py

# Launch TUI in offline mock mode with the Octo-Coder mascot and Cyber Neon theme:
python slapcrt.py --mock --mascot octo --theme cyber-neon

# Headless CI / single-shot mode with a mandatory pytest completion gate and $1.50 budget cap:
python slapcrt.py -p "Fix failing edge case in parser.py" --test-cmd "pytest -q" --budget 1.50
```

---

## Terminal UI & Percussive Maintenance

Built on **Textual** and **Rich**, the SlapCRT cockpit provides real-time operational telemetry without obscuring what the agent is doing:

- **`14×24` Half-Block (`▀`) Pixel-Art Mascots:**
  - **`Retro CRT` (`crt`, default):** A classic 90s beige CRT monitor that reacts to every state (`READY`, `WORKING`, `CHECKING`, `AWAITING Y/N`, `DONE!`, `HALTED`). When **The Slap** triggers, a 5-frame pixel open palm flies in from the left, slaps the side of the monitor (`GLITCH... → INCOMING! → *SLAP!!* → DEGAUSS! → LOCKED IN`), recoils the chassis by 2 px, flashes a golden degauss line across the phosphor screen, and locks back into focus.
  - **`Octo-Coder` (`octo`):** A studio-headphone-wearing coral octopus (`/mascot octo`) with matching 5-frame percussive wake-up animations.
- **Rotating Dual-Tone Headers:** Cycles across 3 balanced `height: 9` ASCII header layouts (`slick-cockpit`, `slick-minimal`, `pallet-industrial`) displaying live session state, active Slap level (`L0–L3`), routed model name, turn count, token usage, and USD spend vs. cap.
- **Smart Sticky Auto-Scroll Feed:** Follows live SSE token streaming while pinned to the bottom; scrolling up (`MouseWheel` / `PgUp`) detaches auto-scroll so you can inspect tool diffs undisturbed, and submitting your next prompt snaps cleanly back to the bottom.
- **Inline Diff Preview & HITL Decision Cards:** Displays compact `- / +` previews on file edits and pauses execution with `[Y]` Approve / `[N]` Halt keyboard cards whenever `PolicyEngine` flags a sensitive operation (such as an unallowlisted network request).

---

## CLI & Slash Commands

### CLI Flags

| Command / Flag | Description |
| :--- | :--- |
| `slapcrt auth` / `slapcrt init` | Interactive masked BYOK setup wizard (`~/.config/slapcrt/providers.json`) |
| `--mock` | Use deterministic offline `MockProvider` (no network calls) |
| `--demo` | Run self-contained offline E2E bug-fix + slap escalation demo and exit |
| `-p, --prompt "<task>"` | Execute a single prompt headlessly and exit with status code `0` or `1` |
| `--test-cmd "<cmd>"` | Require `<cmd>` to exit `0` in `ValidationGate` before allowing `COMPLETED` |
| `--json` | Require final assistant response to be valid JSON |
| `--budget <usd>` | Hard per-session USD spend limit (default: `5.00`) |
| `--theme <id>` | TUI palette: `obsidian-amber` (default) \| `cyber-neon` \| `clean-slate` |
| `--mascot <id>` | Animated sprite: `crt` (`Retro CRT`, default) \| `octo` (`Octo-Coder`) |
| `--resume <session_id>` | Replay `.slapcrt/events/<session_id>.jsonl` and restore Git checkpoint SHA |

### Interactive TUI Slash Commands

| Slash Command | Action |
| :--- | :--- |
| `/slap [0\|1\|2\|3\|reset]` | Deliver a manual percussive slap or drop back to `L0` (`cheap`) |
| `/reset` | Immediately return to `L0` (base/cheap model) and clear the slap banner |
| `/run [cmd]` or `!<cmd>` | Execute a shell command or the last created/edited file directly without LLM tokens |
| `/gates [json \| test <cmd> \| off]` | Inspect or toggle live `ValidationGate` completion rules |
| `/ladder` | Inspect active `cheap → frontier` model routing ladder and current level |
| `/budget [max_usd]` | View session token/USD telemetry or update the per-run USD ceiling |
| `/connect ...` | Hot-swap & persist BYOK provider credentials mid-session without logging secrets |
| `/mascot [crt\|octo]` | Switch between `Retro CRT` and `Octo-Coder` |
| `/themes [id]` | Hot-swap color theme (`obsidian-amber`, `cyber-neon`, `clean-slate`) |
| `/halt [reason]` (or `ESC`) | Trip the Circuit Breaker immediately, commit a Git checkpoint, and halt |
| `/help` / `/quit` | Show command reference or exit TUI |

---

## Repository Layout

```text
slapcrt/
├── slapcrt.py                        # Zero-install convenience launcher
├── pyproject.toml                    # Package metadata, Ruff & Pytest config
├── src/slapcrt/
│   ├── core/                         # UI-agnostic state machine & ReAct engine
│   │   ├── loop.py                   # Single auditable ReAct AgentLoop
│   │   ├── session.py                # Strict SessionController FSM
│   │   ├── escalation.py             # The Slap (L0 -> L1 -> L2 -> L3 -> L0 reset)
│   │   ├── router.py                 # Dynamic cheap/frontier ModelRouter
│   │   ├── validation.py             # Deterministic post-tool & completion Gates
│   │   ├── budget.py                 # Per-run & 24h SQLite USD BudgetGuard
│   │   ├── loop_detect.py            # Identical & ping-pong tool-call detector
│   │   ├── context.py                # Token-budgeted history auto-compaction
│   │   ├── memory.py                 # Persistent indexed MEMORY.md store
│   │   └── persistence/              # Append-only JSONL EventLog, SQLite WAL & GitCheckpointer
│   ├── providers/                    # Zero-SDK async httpx SSE streaming adapters
│   │   ├── sse.py                    # Anthropic (ephemeral cache), OpenAI & OpenAI-compatible
│   │   ├── registry.py               # BYOK config loader, pricing table & /models probe
│   │   └── mock.py                   # Scriptable deterministic MockProvider
│   ├── toolkit/                      # Sandboxed tools, policies & extensibility
│   │   ├── executor.py               # Parallel read batching & sibling-abort ToolExecutor
│   │   ├── policy.py                 # Cross-platform POSIX + PowerShell PolicyEngine
│   │   ├── sandbox.py                # Path jail & timeout-enforced subprocess runner
│   │   ├── skills.py                 # Progressive SKILL.md frontmatter catalog & loader
│   │   ├── mcp_bridge.py             # Model Context Protocol (mcp__<srv>__<tool>) bridge
│   │   ├── hooks.py                  # Pre/post shell lifecycle hooks (SLAPCRT_HOOK_*)
│   │   └── tools/                    # read_file, write_file, edit_file, grep, bash, git, test_runner
│   ├── tui/                          # Reactive Textual terminal cockpit
│   │   ├── app.py                    # SlapCrtApp layout, sticky scroll & keybindings
│   │   ├── mascots.py                # 14x24 half-block pixel engine (Retro CRT & Octo-Coder)
│   │   ├── ascii_fonts.py            # Rotating dual-tone SLAPCRT ASCII banners
│   │   ├── skins.py                  # Color themes & ASCII slap frames
│   │   ├── client.py                 # UI-decoupled HarnessClient snapshot bridge
│   │   └── commands.py               # Interactive slash command router
│   └── cli/                          # CLI entrypoint, masked auth wizard & DI runtime
└── tests/                            # Comprehensive async Pytest + Textual Pilot test suite
    ├── test_providers.py             # SSE parsers, Anthropic caching, BYOK masking & probes
    ├── test_core_and_toolkit.py      # FSM transitions, parallel reads, sibling abort, sandbox
    ├── test_safety_slap_memory_mcp.py# Circuit breakers, Git checkpoints, Slap ladder, MCP, Skills
    └── test_tui_and_e2e.py           # Headless Textual UI pilot, sticky scroll, secret safety & E2E
```

---

## Testing & Quality

Every subsystem—including SSE chunk parsing, Windows/POSIX policy blocking, Git checkpoint creation, `L0 → L3 → L0` cost-arbitrage routing, secret non-leakage in JSONL logs, and headless Textual UI interaction—is verified offline without requiring live API keys:

```bash
# Run the full async test suite (14 integration & unit test suites)
pytest -v

# Run strict static linting (Ruff: E, F, I, B, UP)
ruff check slapcrt.py src tests
```

---

## License

Released under the [MIT License](LICENSE).
