"""
Module `slapcrt.core.escalation` — the **The Slap** escalation engine (`EscalationEngine` + `LadderPolicy`).

How does the 3-step *Percussive Maintenance* ladder (The Slap) work?
- **Level 0 (start):** The task runs on a cheap, fast model (`cheap`, e.g. Haiku / DeepSeek-Flash / 4o-mini).
- **Level 1 (1st gate failure):** We inject a strict corrective block into the `system` prompt
  (`DEFAULT_PERCUSSIVE_PROMPT`) that forbids guessing, apologizing, and shortcuts.
- **Level 2 (2nd gate failure):** We raise `temperature` and set `reasoning_effort="high"` to pull the
  model out of the local minimum of a repeated error.
- **Level 3 (3rd gate failure):** We automatically switch the task to the most powerful model (`frontier`,
  e.g. Claude Sonnet 4 / GPT-4o / o3) **for that one hard step only**!
- **Return after success (`on_success`):** When the `ValidationGate` returns `PASS`, the ladder immediately
  resets back to Level 0 (cheap model) — this is the cost arbitrage at the heart of SlapCRT.
- **Ladder exhaustion:** If even on the `frontier` model we exceed `max_consecutive_failures`,
  the engine returns `action="halt"` (`ladder_exhausted`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..providers.registry import ModelSpec

DEFAULT_PERCUSSIVE_PROMPT = "\n".join(
    [
        "[SLAP PERCUSSIVE MAINTENANCE PROTOCOL ACTIVE]",
        "Your previous attempt FAILED deterministic verification.",
        "1. Stop guessing, apologizing, or summarizing.",
        "2. Inspect actual file contents and error outputs carefully.",
        "3. Do NOT emit placeholders, partial snippets, or unverified claims.",
        "4. Fix the root cause so all deterministic checks pass.",
    ]
)


@dataclass(slots=True)
class LadderPolicy:
    """Escalation ladder configuration (`cheap` and `frontier` models plus the L1–L3 level parameters)."""

    cheap: ModelSpec
    frontier: ModelSpec
    default_temperature: float = 0.2
    level1_prompt: str = DEFAULT_PERCUSSIVE_PROMPT
    level2_temperature: float = 0.6
    level2_reasoning_effort: Literal["low", "medium", "high"] = "high"
    max_consecutive_failures: int = 3


@dataclass(slots=True)
class EscalationDecision:
    action: Literal["retry", "halt"]
    next_level: int
    from_model: str
    to_model: str
    trigger: str
    feedback_message: str | None = None


class EscalationEngine:
    """State machine of The Slap escalation ladder (levels 0..3)."""

    def __init__(self, policy: LadderPolicy) -> None:
        self._policy = policy
        self._level = 0
        self._consecutive_failures = 0

    @property
    def level(self) -> int:
        return self._level

    @property
    def policy_config(self) -> LadderPolicy:
        return self._policy

    def update_models(self, cheap: ModelSpec, frontier: ModelSpec) -> None:
        """Allows swapping the models on the fly (e.g. via the `/connect` command in the TUI)."""
        self._policy.cheap = cheap
        self._policy.frontier = frontier
        self._level = 0
        self._consecutive_failures = 0

    def reset_to_cheap(self) -> tuple[int, str, str]:
        """Immediately rolls the ladder back to level L0 (cheap model) and resets the failure counter."""
        prev_model = self.get_model_for_level(self._level).model
        self._level = 0
        self._consecutive_failures = 0
        next_model = self.get_model_for_level(0).model
        return 0, prev_model, next_model

    def manual_slap(self, target_level: int | None = None) -> tuple[int, str, str]:
        """Manually set the ladder level (`/slap [0|1|2|3]`). Returns `(level, from_model, to_model)`."""
        if target_level == 0:
            return self.reset_to_cheap()
        prev_model = self.get_model_for_level(self._level).model
        if target_level is not None:
            self._level = max(1, min(3, target_level))
        else:
            self._level = min(3, self._level + 1)
        next_model = self.get_model_for_level(self._level).model
        return self._level, prev_model, next_model

    def on_failure(self, turn: int, current_model: str, trigger: str) -> EscalationDecision:
        """Called by `AgentLoop` when a tool or the `ValidationGate` reports a failure."""
        self._consecutive_failures += 1

        if self._consecutive_failures > self._policy.max_consecutive_failures:
            return EscalationDecision(
                action="halt",
                next_level=self._level,
                from_model=current_model,
                to_model=current_model,
                trigger=f"Ladder exhausted after {self._consecutive_failures} failures: {trigger}",
            )

        self._level = min(3, self._level + 1)
        next_spec = self.get_model_for_level(self._level)
        model_note = f" -> model {next_spec.model}" if self._level == 3 else ""

        return EscalationDecision(
            action="retry",
            next_level=self._level,
            from_model=current_model,
            to_model=next_spec.model,
            trigger=trigger,
            feedback_message=(
                f"[SLAP L{self._level}] Verification failed ({trigger}). "
                f"Escalating precision to level {self._level}{model_note}."
            ),
        )

    def on_partial_progress(
        self, turn: int, current_model: str, trigger: str
    ) -> EscalationDecision:
        """Called when a test gate still fails but shows measurable progress (e.g. 4/10 -> 9/10).

        Resets consecutive-failure streak and holds the current model tier instead of escalating
        prematurely to L3 frontier, returning compact delta feedback.
        """
        _ = turn
        self._consecutive_failures = 0
        return EscalationDecision(
            action="retry",
            next_level=self._level,
            from_model=current_model,
            to_model=current_model,
            trigger=trigger,
            feedback_message=(
                f"[PARTIAL PROGRESS at L{self._level}] You fixed some tests — keep going and "
                f"resolve the remaining failure(s):\n{trigger}"
            ),
        )

    def on_success(self) -> None:
        """Called after a green `ValidationGate` — resets the ladder back to the cheap model (L0)."""
        self._level = 0
        self._consecutive_failures = 0

    def get_model_for_level(self, level: int) -> ModelSpec:
        return self._policy.frontier if level >= 3 else self._policy.cheap

    def get_overrides_for_level(
        self, level: int
    ) -> tuple[str | None, float, Literal["low", "medium", "high"] | None]:
        """Returns `(system_append, temperature, reasoning_effort)` for the given ladder level."""
        if level <= 0:
            return None, self._policy.default_temperature, None
        if level == 1:
            return self._policy.level1_prompt, self._policy.default_temperature, None
        if level == 2:
            return (
                self._policy.level1_prompt,
                self._policy.level2_temperature,
                self._policy.level2_reasoning_effort,
            )
        return (
            self._policy.level1_prompt,
            self._policy.default_temperature,
            self._policy.level2_reasoning_effort,
        )

    @staticmethod
    def load_policy_from_file(file_path: str | Path) -> LadderPolicy:
        raw = json.loads(Path(file_path).read_text(encoding="utf-8"))
        cheap_raw = raw["cheap"]
        frontier_raw = raw["frontier"]
        return LadderPolicy(
            cheap=ModelSpec(
                provider_id=cheap_raw["providerId"],
                model=cheap_raw["model"],
            ),
            frontier=ModelSpec(
                provider_id=frontier_raw["providerId"],
                model=frontier_raw["model"],
            ),
            default_temperature=float(raw.get("defaultTemperature", 0.2)),
            level1_prompt=str(raw.get("level1Prompt", DEFAULT_PERCUSSIVE_PROMPT)),
            level2_temperature=float(raw.get("level2Temperature", 0.6)),
            max_consecutive_failures=int(raw.get("maxConsecutiveFailures", 3)),
        )
