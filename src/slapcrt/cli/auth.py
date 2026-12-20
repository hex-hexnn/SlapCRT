"""
Module `slapcrt.cli.auth` — interactive BYOK setup wizard (`slapcrt auth` / `slapcrt init`).

Security features:
1. Masked API key input (`*` on Windows via `msvcrt.getwch()`, on Linux/macOS via `getpass`),
2. Immediate `GET /models` connection test, listing the models detected on the account,
3. Storage outside any Git repository, in `~/.config/slapcrt/providers.json`.
"""

from __future__ import annotations

import getpass
import sys
from dataclasses import dataclass
from pathlib import Path

from ..providers.registry import (
    ProviderKind,
    ProviderRegistry,
    mask_api_key,
    save_provider_config,
    test_provider_connection,
)


@dataclass(frozen=True, slots=True)
class _Preset:
    label: str
    provider_id: str
    kind: ProviderKind
    default_base_url: str
    default_cheap: str
    default_frontier: str


PRESETS: tuple[_Preset, ...] = (
    _Preset(
        label="Cheaper Inference / OpenAI-compatible (Cheaper Inference, OpenRouter, Ollama, vLLM)",
        provider_id="cheaper",
        kind="openai-compatible",
        default_base_url="https://api.cheaperinference.com/v1",
        default_cheap="gpt-4o-mini",
        default_frontier="gpt-4o",
    ),
    _Preset(
        label="Anthropic (Claude)",
        provider_id="anthropic",
        kind="anthropic",
        default_base_url="https://api.anthropic.com/v1",
        default_cheap="claude-3-5-haiku-latest",
        default_frontier="claude-sonnet-4-20250514",
    ),
    _Preset(
        label="OpenAI (GPT / o3)",
        provider_id="openai",
        kind="openai",
        default_base_url="https://api.openai.com/v1",
        default_cheap="gpt-4o-mini",
        default_frontier="gpt-4o",
    ),
)


def _ask_masked_secret(prompt: str) -> str:
    """Reads the API key from the terminal, showing `*` instead of the real characters on Windows."""
    if not sys.stdin.isatty():
        return input(prompt).strip()

    if sys.platform == "win32":
        import msvcrt

        sys.stdout.write(prompt)
        sys.stdout.flush()
        chars: list[str] = []
        while True:
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(chars).strip()
            if ch == "\x03":
                sys.stdout.write("\n")
                raise KeyboardInterrupt
            if ch in ("\x08", "\x7f"):
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            chars.append(ch)
            sys.stdout.write("*")
            sys.stdout.flush()

    return getpass.getpass(prompt).strip()


async def run_auth_wizard(config_path: Path | None = None) -> int:
    target = config_path or ProviderRegistry.get_default_config_path()
    print("=== SlapCRT (`slapcrt`) — BYOK Provider Setup ===")
    print(f"Config file: {target}")
    print("(Stored outside project repos so API keys are never committed to Git.)\n")

    print("Select provider type:")
    for idx, p in enumerate(PRESETS, start=1):
        print(f"  {idx}) {p.label}")

    choice_raw = input("\nChoice [1]: ").strip()
    try:
        choice_idx = max(0, min(len(PRESETS) - 1, int(choice_raw) - 1)) if choice_raw else 0
    except ValueError:
        choice_idx = 0
    preset = PRESETS[choice_idx]

    provider_id = input(f"Provider ID [{preset.provider_id}]: ").strip() or preset.provider_id
    base_url = (
        input(f"Base URL [{preset.default_base_url}]: ").strip() or preset.default_base_url
    )
    api_key = _ask_masked_secret("API Key (hidden, leave empty for local Ollama): ")

    detected_models: list[str] = []
    verify_raw = input("Test connection via GET /models now? [Y/n]: ").strip().lower()
    if verify_raw != "n":
        sys.stdout.write("Testing connection... ")
        sys.stdout.flush()
        probe = await test_provider_connection(
            kind=preset.kind,
            base_url=base_url,
            api_key=api_key or None,
        )
        if probe.ok:
            detected_models = probe.models
            print(f"OK (HTTP {probe.status})")
            if detected_models:
                print(f"Sample models: {', '.join(detected_models[:6])}")
        else:
            print(f"FAILED ({probe.error or 'unknown error'})")
            keep = input("Save configuration anyway? [y/N]: ").strip().lower()
            if keep != "y":
                print("Aborted without saving.")
                return 1

    def_cheap = detected_models[0] if detected_models else preset.default_cheap
    def_frontier = detected_models[1] if len(detected_models) > 1 else preset.default_frontier

    cheap_model = input(f"Cheap model (L0-L2) [{def_cheap}]: ").strip() or def_cheap
    frontier_model = input(f"Frontier model (Slap L3) [{def_frontier}]: ").strip() or def_frontier

    entry: dict[str, object] = {"kind": preset.kind, "baseUrl": base_url}
    if api_key:
        entry["apiKey"] = api_key
    if preset.kind == "anthropic":
        entry["enablePromptCaching"] = True

    save_provider_config(
        provider_id=provider_id,
        entry=entry,
        cheap_model=cheap_model,
        frontier_model=frontier_model,
        config_path=target,
    )

    print("\nSaved BYOK configuration:")
    print(f"  Provider : {provider_id} ({preset.kind})")
    print(f"  Base URL : {base_url}")
    print(f"  API Key  : {mask_api_key(api_key or None)}")
    print(f"  Ladder   : {cheap_model} (cheap) -> {frontier_model} (frontier)")
    print(f"  Path     : {target}")
    return 0
