"""
Module `slapcrt.evals.telemetry` — Event Sourcing JSONL replay and telemetry aggregation.

Reconstructs rich observability metrics directly from any append-only `.jsonl` event log:
- Per-model cost attribution (turns, input/output tokens, prompt-cache reads, USD cost, latency),
- Tool usage breakdown (call count, error count, total execution time),
- ValidationGate pass/fail counts, Slap escalation path, and Circuit Breaker halt metadata.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.events import SessionEvent


@dataclass(slots=True)
class ModelTelemetry:
    """Aggregated token, cache, latency, and cost metrics for a single model."""

    model: str
    turns: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    total_latency_ms: int = 0

    @property
    def avg_latency_ms(self) -> float:
        return round(self.total_latency_ms / self.turns, 1) if self.turns else 0.0

    @property
    def cache_hit_rate(self) -> float:
        return round((self.cache_read_tokens / self.tokens_in) * 100.0, 1) if self.tokens_in else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["avg_latency_ms"] = self.avg_latency_ms
        d["cache_hit_rate"] = self.cache_hit_rate
        return d


@dataclass(slots=True)
class ToolTelemetry:
    """Aggregated invocation, error, and latency statistics for a single tool."""

    tool: str
    calls: int = 0
    errors: int = 0
    total_duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SessionTelemetry:
    """Complete telemetry summary reconstructed by replaying a JSONL event stream."""

    session_id: str
    final_state: str
    total_events: int
    turns: int
    tokens_in: int
    tokens_out: int
    cache_read_tokens: int
    cost_usd: float
    wall_duration_ms: int
    model_sequence: list[str] = field(default_factory=list)
    by_model: dict[str, ModelTelemetry] = field(default_factory=dict)
    by_tool: dict[str, ToolTelemetry] = field(default_factory=dict)
    escalations: list[dict[str, Any]] = field(default_factory=list)
    gate_passes: int = 0
    gate_fails: int = 0
    halt_reason: str | None = None
    checkpoint_shas: list[str] = field(default_factory=list)
    user_prompt: str = ""

    @property
    def cache_hit_rate(self) -> float:
        return round((self.cache_read_tokens / self.tokens_in) * 100.0, 1) if self.tokens_in else 0.0

    @property
    def max_escalation_level(self) -> int:
        if not self.escalations:
            return 0
        return max(int(e.get("level", 0)) for e in self.escalations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "final_state": self.final_state,
            "total_events": self.total_events,
            "turns": self.turns,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "cost_usd": round(self.cost_usd, 8),
            "wall_duration_ms": self.wall_duration_ms,
            "model_sequence": list(self.model_sequence),
            "by_model": {k: v.to_dict() for k, v in self.by_model.items()},
            "by_tool": {k: v.to_dict() for k, v in self.by_tool.items()},
            "escalations": list(self.escalations),
            "max_escalation_level": self.max_escalation_level,
            "gate_passes": self.gate_passes,
            "gate_fails": self.gate_fails,
            "halt_reason": self.halt_reason,
            "checkpoint_shas": list(self.checkpoint_shas),
            "user_prompt": self.user_prompt,
        }


class TrajectoryAnalyzer:
    """Replays an immutable JSONL event stream and computes full cost/tool/escalation telemetry."""

    @staticmethod
    def load_events_from_jsonl(jsonl_path: str | Path) -> list[SessionEvent]:
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Event log file not found: {path}")
        events: list[SessionEvent] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events

    @classmethod
    def from_jsonl_file(cls, jsonl_path: str | Path) -> tuple[SessionTelemetry, list[SessionEvent]]:
        events = cls.load_events_from_jsonl(jsonl_path)
        return cls.from_events(events), events

    @staticmethod
    def from_events(events: list[SessionEvent]) -> SessionTelemetry:
        if not events:
            return SessionTelemetry(
                session_id="unknown",
                final_state="IDLE",
                total_events=0,
                turns=0,
                tokens_in=0,
                tokens_out=0,
                cache_read_tokens=0,
                cost_usd=0.0,
                wall_duration_ms=0,
            )

        session_id = str(events[0].get("session", "unknown"))
        timestamps = [int(e["t"]) for e in events if isinstance(e.get("t"), (int, float))]
        wall_ms = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0

        final_state = "IDLE"
        turns = 0
        tokens_in = 0
        tokens_out = 0
        cache_read_tokens = 0
        cost_usd = 0.0
        model_sequence: list[str] = []
        by_model: dict[str, ModelTelemetry] = {}
        by_tool: dict[str, ToolTelemetry] = {}
        escalations: list[dict[str, Any]] = []
        gate_passes = 0
        gate_fails = 0
        halt_reason: str | None = None
        checkpoint_shas: list[str] = []
        user_prompt = ""

        for evt in events:
            etype = evt.get("type")
            if etype == "state_change":
                final_state = str(evt.get("to", final_state))
            elif etype == "user_message" and not user_prompt:
                user_prompt = str(evt.get("text", ""))
            elif etype == "model_stream":
                turns += 1
                model = str(evt.get("model", "unknown"))
                tin = int(evt.get("tokensIn", 0) or 0)
                tout = int(evt.get("tokensOut", 0) or 0)
                cread = int(evt.get("cacheReadTokens", 0) or 0)
                cost = float(evt.get("costUsd", 0.0) or 0.0)
                lat = int(evt.get("latencyMs", 0) or 0)

                tokens_in += tin
                tokens_out += tout
                cache_read_tokens += cread
                cost_usd = round(cost_usd + cost, 8)
                model_sequence.append(model)

                mt = by_model.setdefault(model, ModelTelemetry(model=model))
                mt.turns += 1
                mt.tokens_in += tin
                mt.tokens_out += tout
                mt.cache_read_tokens += cread
                mt.cost_usd = round(mt.cost_usd + cost, 8)
                mt.total_latency_ms += lat
            elif etype == "tool_result":
                tname = str(evt.get("tool", "unknown"))
                tt = by_tool.setdefault(tname, ToolTelemetry(tool=tname))
                tt.calls += 1
                if evt.get("isError"):
                    tt.errors += 1
                tt.total_duration_ms += int(evt.get("durationMs", 0) or 0)
            elif etype == "validation":
                if evt.get("verdict") == "pass":
                    gate_passes += 1
                else:
                    gate_fails += 1
            elif etype == "escalation":
                escalations.append(
                    {
                        "turn": int(evt.get("turn", 0) or 0),
                        "level": int(evt.get("level", 0) or 0),
                        "from": str(evt.get("from", "")),
                        "to": str(evt.get("to", "")),
                        "trigger": str(evt.get("trigger", "")),
                    }
                )
            elif etype == "circuit_breaker":
                halt_reason = str(evt.get("reason", "unknown"))
                sha = evt.get("checkpointSha")
                if sha:
                    checkpoint_shas.append(str(sha))
            elif etype == "checkpoint":
                sha = evt.get("sha")
                if sha and str(sha) not in checkpoint_shas:
                    checkpoint_shas.append(str(sha))

        return SessionTelemetry(
            session_id=session_id,
            final_state=final_state,
            total_events=len(events),
            turns=turns,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cache_read_tokens=cache_read_tokens,
            cost_usd=cost_usd,
            wall_duration_ms=wall_ms,
            model_sequence=model_sequence,
            by_model=by_model,
            by_tool=by_tool,
            escalations=escalations,
            gate_passes=gate_passes,
            gate_fails=gate_fails,
            halt_reason=halt_reason,
            checkpoint_shas=checkpoint_shas,
            user_prompt=user_prompt,
        )
