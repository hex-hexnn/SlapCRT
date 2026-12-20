"""
Module `slapcrt.core.router` — the model router (`ModelRouter`).
Maps the current escalation level from `EscalationEngine` to a concrete `ModelProvider` instance from `ProviderRegistry`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..providers.registry import ModelSpec, ProviderRegistry
from ..providers.types import ModelPricing, ModelProvider
from .escalation import EscalationEngine


@dataclass(slots=True)
class RoutedModelSelection:
    provider: ModelProvider
    model: str
    pricing: ModelPricing | None = None
    system_append: str | None = None
    temperature: float | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None


class ModelRouter:
    """Selects the right model, pricing and call parameters for the current `AgentLoop` turn."""

    def __init__(self, registry: ProviderRegistry, escalation: EscalationEngine) -> None:
        self._registry = registry
        self._escalation = escalation

    def current(self, escalation_level: int | None = None) -> ModelSpec:
        lvl = self._escalation.level if escalation_level is None else escalation_level
        return self._escalation.get_model_for_level(lvl)

    def select(self, _turn: int, escalation_level: int) -> RoutedModelSelection:
        spec = self._escalation.get_model_for_level(escalation_level)
        provider = self._registry.get(spec.provider_id)
        pricing = spec.pricing or self._registry.get_pricing(spec.model)
        sys_append, temp, effort = self._escalation.get_overrides_for_level(escalation_level)

        return RoutedModelSelection(
            provider=provider,
            model=spec.model,
            pricing=pricing,
            system_append=sys_append,
            temperature=temp,
            reasoning_effort=effort,
        )
