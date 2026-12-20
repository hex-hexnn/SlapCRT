"""
Adapter `OpenAICompatibleProvider` — support for LocalLLaMA servers (Ollama, llama.cpp, vLLM, LM Studio)
and external OpenAI-compatible gateways (e.g. Cheaper Inference, OpenRouter).

Inherits full SSE streaming support from `OpenAIProvider`, but:
1. Does not require an API key (`require_api_key=False`), because local Ollama does not need one.
2. Disables `stream_options.include_usage` by default, since some local servers do not support it
   (instead it falls back to token estimation if the server does not return `usage`).
"""

from __future__ import annotations

import httpx

from .openai import OpenAIProvider


class OpenAICompatibleProvider(OpenAIProvider):
    """Adapter for local models (Ollama/vLLM) and OpenAI-compatible proxies."""

    def __init__(
        self,
        provider_id: str = "local",
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        include_stream_usage: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            provider_id=provider_id,
            base_url=base_url,
            extra_headers=extra_headers,
            include_stream_usage=include_stream_usage,
            require_api_key=False,
            transport=transport,
        )
