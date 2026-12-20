"""
Main **SlapCRT** (`slapcrt`) package — *Percussive Maintenance for AI Coding Agents*.

The project architecture is split into 4 strictly separated layers:
1. `slapcrt.providers` — streaming LLM adapters (Anthropic, OpenAI, LocalLLaMA, Mock) + BYOK registry.
2. `slapcrt.toolkit`   — built-in tools, concurrent executor, PolicyEngine, Sandbox, Skills and MCP.
3. `slapcrt.core`      — session engine and a single ReAct loop (The Slap, Gates, Circuit Breaker, Memory, JSONL+SQLite).
                         NOTE: `core` does NOT import anything from the `tui` layer (a hard architectural boundary).
4. `slapcrt.tui`       — reactive terminal UI built with Textual (Retro CRT / Octo-Coder mascots, 3 headers, sticky scroll).
"""

CORE_VERSION = "0.1.0"

__all__ = ["CORE_VERSION"]
