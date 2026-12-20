"""
Module `slapcrt.providers.registry` — BYOK (Bring Your Own Key) provider registry, pricing table and safe saving.

API key loading hierarchy (in line with the standards of modern CLI tools):
1. Environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `SLAPCRT_LOCAL_BASE_URL`) — highest priority.
2. The user's global file `~/.config/slapcrt/providers.json` (with an automatic read fallback
   to `~/.config/whip/providers.json` if keys have already been saved there previously).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from .adapters import AnthropicProvider, OpenAICompatibleProvider, OpenAIProvider
from .types import ModelPricing, ModelProvider

ProviderKind = Literal["anthropic", "openai", "openai-compatible"]


@dataclass(slots=True)
class ModelSpec:
    """Points to a specific model at a specific provider (e.g. `cheaper` + `deepseek-v4-flash`)."""

    provider_id: str
    model: str
    pricing: ModelPricing | None = None


@dataclass(slots=True)
class ConnectionTestResult:
    """Result of the test `GET /models` request made while configuring a key in `slapcrt auth`."""

    ok: bool
    models: list[str] = field(default_factory=list)
    status: int | None = None
    error: str | None = None


# Default pricing of popular models (in USD per 1M tokens) used to compute costs in `BudgetGuard`
DEFAULT_PRICING: dict[str, ModelPricing] = {
    "claude-3-5-haiku-latest": ModelPricing(0.8, 4.0, 0.08),
    "claude-sonnet-4-20250514": ModelPricing(3.0, 15.0, 0.3),
    "claude-3-7-sonnet-latest": ModelPricing(3.0, 15.0, 0.3),
    "gpt-4o-mini": ModelPricing(0.15, 0.6),
    "gpt-4o": ModelPricing(2.5, 10.0),
    "o3-mini": ModelPricing(1.1, 4.4),
}


def calculate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    pricing: ModelPricing | None,
    cache_read_tokens: int | None = None,
) -> float:
    """Converts consumed tokens into a cost in US dollars (USD), rounded to 8 decimal places."""
    if pricing is None:
        return 0.0
    in_cost = (input_tokens / 1_000_000) * pricing.input_per_million_usd
    out_cost = (output_tokens / 1_000_000) * pricing.output_per_million_usd
    cache_cost = (
        (cache_read_tokens / 1_000_000) * pricing.cache_read_per_million_usd
        if cache_read_tokens and pricing.cache_read_per_million_usd
        else 0.0
    )
    return round(in_cost + out_cost + cache_cost, 8)


def mask_api_key(secret: str | None) -> str:
    """
    Masks the API key before displaying it in the terminal or TUI (e.g. `ci_live_1234567890abcd` -> `ci_l••••••••abcd`).
    The raw key NEVER ends up in `.jsonl` logs, the SQLite database or the message history.
    """
    if not secret:
        return "(none)"
    trimmed = secret.strip()
    if len(trimmed) <= 8:
        return "••••••••"
    return f"{trimmed[:4]}••••••••{trimmed[-4:]}"


async def test_provider_connection(
    kind: ProviderKind,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_sec: float = 6.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ConnectionTestResult:
    """Sends a quick `GET /models` ping to verify that the API key and the `base_url` address are valid."""
    default_url = (
        "https://api.anthropic.com/v1"
        if kind == "anthropic"
        else "https://api.openai.com/v1"
        if kind == "openai"
        else "http://127.0.0.1:11434/v1"
    )
    base = (base_url or default_url).rstrip("/")

    headers: dict[str, str] = {}
    if kind == "anthropic":
        if api_key:
            headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    elif api_key:
        headers["authorization"] = f"Bearer {api_key}"

    try:
        async with httpx.AsyncClient(transport=transport, timeout=timeout_sec) as client:
            res = await client.get(f"{base}/models", headers=headers)
            if res.status_code >= 400:
                return ConnectionTestResult(
                    ok=False,
                    status=res.status_code,
                    error=f"HTTP {res.status_code}: {res.text[:140]}",
                )
            data = res.json() if res.content else {}
            raw_list = data.get("data") if isinstance(data, dict) else []
            models = [
                str(item["id"])
                for item in (raw_list or [])
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            ][:10]
            return ConnectionTestResult(ok=True, status=res.status_code, models=models)
    except Exception as exc:
        return ConnectionTestResult(ok=False, error=str(exc))


# Tell Pytest that the utility function `test_provider_connection` is not a test case!
test_provider_connection.__test__ = False  # type: ignore[attr-defined]


def save_provider_config(
    provider_id: str,
    entry: dict[str, Any],
    cheap_model: str | None = None,
    frontier_model: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """
    Safely saves or updates the provider configuration in `~/.config/slapcrt/providers.json`
    (outside any Git repository) with `0600` permissions.
    """
    target = config_path or ProviderRegistry.get_default_config_path()
    existing: dict[str, Any] = {}
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    providers_map = dict(existing.get("providers") or {})
    providers_map[provider_id] = entry

    models_map = dict(existing.get("models") or {})
    if cheap_model:
        models_map["cheap"] = {"providerId": provider_id, "model": cheap_model}
    if frontier_model:
        models_map["frontier"] = {"providerId": provider_id, "model": frontier_model}

    updated: dict[str, Any] = {
        **existing,
        "providers": providers_map,
        "models": models_map,
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass

    return updated


class ProviderRegistry:
    """Central registry of active LLM providers and pricing rates."""

    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}
        self._pricing: dict[str, ModelPricing] = dict(DEFAULT_PRICING)

    def register(self, provider: ModelProvider) -> None:
        self._providers[provider.id] = provider

    def get(self, provider_id: str) -> ModelProvider:
        if provider_id not in self._providers:
            available = ", ".join(self._providers.keys())
            raise KeyError(
                f'Provider "{provider_id}" is not registered. Available: [{available}]'
            )
        return self._providers[provider_id]

    def has(self, provider_id: str) -> bool:
        return provider_id in self._providers

    def list_ids(self) -> list[str]:
        return list(self._providers.keys())

    def set_pricing(self, model: str, pricing: ModelPricing) -> None:
        self._pricing[model] = pricing

    def get_pricing(self, model: str) -> ModelPricing | None:
        return self._pricing.get(model)

    @staticmethod
    def get_default_config_path() -> Path:
        return Path.home() / ".config" / "slapcrt" / "providers.json"

    @classmethod
    def from_environment_and_file(
        cls,
        config_path: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[ProviderRegistry, dict[str, Any]]:
        """Builds a registry from the `~/.config/slapcrt/providers.json` file and environment variables."""
        registry = cls()
        environ = env if env is not None else dict(os.environ)
        if config_path is not None:
            path = config_path
        else:
            primary = cls.get_default_config_path()
            legacy = Path.home() / ".config" / "whip" / "providers.json"
            path = primary if primary.exists() or not legacy.exists() else legacy
        config: dict[str, Any] = {}

        if path.exists():
            config = json.loads(path.read_text(encoding="utf-8"))

        # Custom pricing from the configuration file
        for model_name, price_obj in (config.get("pricing") or {}).items():
            if isinstance(price_obj, dict):
                registry.set_pricing(
                    model_name,
                    ModelPricing(
                        input_per_million_usd=float(price_obj.get("inputPerMillionUsd", 0.0)),
                        output_per_million_usd=float(price_obj.get("outputPerMillionUsd", 0.0)),
                        cache_read_per_million_usd=(
                            float(price_obj["cacheReadPerMillionUsd"])
                            if "cacheReadPerMillionUsd" in price_obj
                            else None
                        ),
                    ),
                )

        # Providers defined in the `providers.json` file
        for pid, entry in (config.get("providers") or {}).items():
            if not isinstance(entry, dict):
                continue
            kind = entry.get("kind")
            api_key = entry.get("apiKey") or (
                environ.get(entry["apiKeyEnv"]) if entry.get("apiKeyEnv") else None
            )
            base_url = entry.get("baseUrl")

            if kind == "anthropic" and api_key:
                registry.register(
                    AnthropicProvider(
                        api_key=api_key,
                        provider_id=pid,
                        base_url=base_url or "https://api.anthropic.com/v1",
                        enable_prompt_caching=bool(entry.get("enablePromptCaching", True)),
                    )
                )
            elif kind == "openai" and api_key:
                registry.register(
                    OpenAIProvider(
                        api_key=api_key,
                        provider_id=pid,
                        base_url=base_url or "https://api.openai.com/v1",
                    )
                )
            elif kind == "openai-compatible":
                registry.register(
                    OpenAICompatibleProvider(
                        provider_id=pid,
                        base_url=base_url or "http://127.0.0.1:11434/v1",
                        api_key=api_key,
                    )
                )

        # Automatically wire up environment variables if they were not overridden in the file
        if not registry.has("anthropic") and environ.get("ANTHROPIC_API_KEY"):
            registry.register(
                AnthropicProvider(
                    api_key=environ["ANTHROPIC_API_KEY"],
                    provider_id="anthropic",
                    base_url=environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
                )
            )

        if not registry.has("openai") and environ.get("OPENAI_API_KEY"):
            registry.register(
                OpenAIProvider(
                    api_key=environ["OPENAI_API_KEY"],
                    provider_id="openai",
                    base_url=environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                )
            )

        local_url = environ.get("SLAPCRT_LOCAL_BASE_URL") or environ.get("WHIP_LOCAL_BASE_URL")
        if not registry.has("local") and local_url:
            registry.register(
                OpenAICompatibleProvider(
                    provider_id="local",
                    base_url=local_url,
                    api_key=environ.get("SLAPCRT_LOCAL_API_KEY")
                    or environ.get("WHIP_LOCAL_API_KEY"),
                )
            )

        return registry, config
