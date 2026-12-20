"""
Module `slapcrt.providers.mock` — a deterministic LLM provider for tests and the `slapcrt --mock` mode.

Why do we build our own `MockProvider`?
1. It lets us run 100% of unit, integration and E2E tests in a fraction of a second, fully OFFLINE
   and for $0.00 (a pattern from OpenHands).
2. It records every request it receives in `self.requests`, so in tests we can precisely verify
   that the **The Slap** mechanism actually injected the strict prompt (L1), raised the temperature (L2)
   and switched the model to a frontier one (L3).
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
from collections.abc import AsyncIterator, Callable

from .types import (
    AbortSignal,
    ChatRequest,
    StreamBlock,
    TextBlock,
    ToolUseBlock,
    UsageBlock,
    estimate_token_count,
)

# A single turn in the mock script can be a fixed list of blocks or a function `(req, index) -> list[StreamBlock]`
MockTurnResponder = list[StreamBlock] | Callable[[ChatRequest, int], list[StreamBlock]]


class MockProvider:
    """A scriptable, 100% deterministic LLM provider."""

    def __init__(
        self,
        provider_id: str = "mock",
        script: list[MockTurnResponder] | None = None,
        fallback: Callable[[ChatRequest, int], list[StreamBlock]] | None = None,
        chunk_delay_sec: float = 0.0,
    ) -> None:
        self._id = provider_id
        self._script: list[MockTurnResponder] = list(script or [])
        self._fallback = fallback
        self._chunk_delay_sec = chunk_delay_sec
        self._call_cursor = 0
        # History of all requests sent to this provider (for assertions in tests)
        self.requests: list[ChatRequest] = []

    @property
    def id(self) -> str:
        return self._id

    def enqueue(self, *turns: MockTurnResponder) -> None:
        """Appends further scripted responses to the script queue (useful in multi-turn tests)."""
        self._script.extend(turns)

    async def stream(
        self, req: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamBlock]:
        """Streams the scripted blocks and automatically appends a `UsageBlock` if none was provided."""
        if signal is not None:
            signal.raise_if_aborted()

        index = self._call_cursor
        self._call_cursor += 1
        # Store a deep copy of the request so later mutations of the message list don't alter the test history
        self.requests.append(copy.deepcopy(req))

        responder: MockTurnResponder | None = (
            self._script[index] if index < len(self._script) else self._fallback
        )
        if responder is None:
            blocks: list[StreamBlock] = [TextBlock(text=f"[mock:{self._id}] ok")]
        elif callable(responder):
            blocks = responder(req, index)
        else:
            blocks = responder

        emitted_usage = False
        output_chars = 0

        for block in blocks:
            if signal is not None:
                signal.raise_if_aborted()
            if self._chunk_delay_sec > 0:
                await asyncio.sleep(self._chunk_delay_sec)
                if signal is not None:
                    signal.raise_if_aborted()

            if isinstance(block, UsageBlock):
                emitted_usage = True
            elif isinstance(block, TextBlock):
                output_chars += len(block.text)
            elif isinstance(block, ToolUseBlock):
                output_chars += len(json.dumps(block.input)) + len(block.name)

            yield block

        # If the script didn't supply its own `UsageBlock`, compute a deterministic token usage
        if not emitted_usage:
            serialized_in = str(req.messages) + (req.system or "")
            yield UsageBlock(
                input_tokens=self.count_tokens(serialized_in),
                output_tokens=max(1, math.ceil(output_chars / 4)),
            )

    def count_tokens(self, text: str) -> int:
        return estimate_token_count(text)
