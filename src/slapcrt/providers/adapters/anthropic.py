"""
Adapter `AnthropicProvider` — support for the Anthropic Messages API (`/v1/messages`) over an SSE stream.

Key mechanisms used in this file (identical to the TypeScript version):
1. **Prompt Caching (`cache_control: {"type": "ephemeral"}`)** — we mark the system prompt and the
   last tool in the `tools` array with it, which can save up to 90% of input-token costs
   in long coding sessions.
2. **Merging tool results (`tool_result`)** — the Anthropic API requires the results of multiple parallel
   tools from a single turn to be placed inside ONE message with the role `"user"`, as a list of
   `tool_result` blocks. The `_convert_messages()` method takes care of this automatically.
3. **Assembling streamed JSON (`input_json_delta`)** — tool arguments arrive from the server
   in small chunks of text, which we buffer until the `content_block_stop` event.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..sse import parse_sse_stream
from ..types import (
    AbortSignal,
    ChatMessage,
    ChatRequest,
    StreamBlock,
    TextBlock,
    TextPart,
    ToolResultPart,
    ToolUseBlock,
    ToolUsePart,
    UsageBlock,
    estimate_token_count,
)


class AnthropicProvider:
    """Real BYOK adapter for Claude models (Anthropic Messages API)."""

    def __init__(
        self,
        api_key: str,
        provider_id: str = "anthropic",
        base_url: str = "https://api.anthropic.com/v1",
        anthropic_version: str = "2023-06-01",
        enable_prompt_caching: bool = True,
        default_max_tokens: int = 4096,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("AnthropicProvider wymaga niepustego klucza api_key")
        self._id = provider_id
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._anthropic_version = anthropic_version
        self._enable_prompt_caching = enable_prompt_caching
        self._default_max_tokens = default_max_tokens
        # An optional `transport` (e.g. `httpx.MockTransport`) lets us test full SSE parsing without a network!
        self._transport = transport

    @property
    def id(self) -> str:
        return self._id

    def count_tokens(self, text: str) -> int:
        return estimate_token_count(text)

    async def stream(
        self, req: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamBlock]:
        """Sends a POST `/messages` request and converts SSE events into unified `StreamBlock`s."""
        payload = self._build_payload(req)
        headers = {
            "content-type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
        }

        async with httpx.AsyncClient(transport=self._transport, timeout=120.0) as client:
            async with client.stream(
                "POST", f"{self._base_url}/messages", headers=headers, json=payload
            ) as response:
                if response.status_code >= 400:
                    err_body = (await response.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"Anthropic API error ({response.status_code}): {err_body}"
                    )

                input_tokens = 0
                output_tokens = 0
                cache_read_tokens = 0
                cache_write_tokens = 0
                active_tool: dict[str, str] | None = None

                async for evt in parse_sse_stream(response.aiter_bytes(), signal):
                    if not evt.data or evt.data == "[DONE]":
                        continue

                    parsed: dict[str, Any] = json.loads(evt.data)
                    evt_type = parsed.get("type") or evt.event

                    if evt_type == "message_start":
                        usage = (parsed.get("message") or {}).get("usage") or {}
                        input_tokens += int(usage.get("input_tokens", 0))
                        output_tokens += int(usage.get("output_tokens", 0))
                        cache_read_tokens += int(usage.get("cache_read_input_tokens", 0))
                        cache_write_tokens += int(usage.get("cache_creation_input_tokens", 0))

                    elif evt_type == "content_block_start":
                        block = parsed.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            active_tool = {
                                "id": str(block.get("id", "")),
                                "name": str(block.get("name", "")),
                                "json_buf": "",
                            }
                        elif block.get("type") == "text" and block.get("text"):
                            yield TextBlock(text=str(block["text"]))

                    elif evt_type == "content_block_delta":
                        delta = parsed.get("delta") or {}
                        if delta.get("type") == "text_delta" and "text" in delta:
                            yield TextBlock(text=str(delta["text"]))
                        elif (
                            delta.get("type") == "input_json_delta"
                            and "partial_json" in delta
                            and active_tool is not None
                        ):
                            active_tool["json_buf"] += str(delta["partial_json"])

                    elif evt_type == "content_block_stop":
                        if active_tool is not None:
                            raw_json = active_tool["json_buf"].strip()
                            tool_input = json.loads(raw_json) if raw_json else {}
                            yield ToolUseBlock(
                                id=active_tool["id"],
                                name=active_tool["name"],
                                input=tool_input,
                            )
                            active_tool = None

                    elif evt_type == "message_delta":
                        usage = parsed.get("usage") or {}
                        if "output_tokens" in usage:
                            output_tokens = int(usage["output_tokens"])

                    elif evt_type == "error":
                        err = parsed.get("error") or {}
                        raise RuntimeError(f"Anthropic stream error: {err.get('message', evt.data)}")

                yield UsageBlock(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cache_read_tokens if cache_read_tokens > 0 else None,
                    cache_write_tokens=cache_write_tokens if cache_write_tokens > 0 else None,
                )

    def _build_payload(self, req: ChatRequest) -> dict[str, Any]:
        """Builds a JSON body that conforms to the Anthropic Messages API specification."""
        payload: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens or self._default_max_tokens,
            "messages": self._convert_messages(req.messages),
            "stream": True,
        }

        if req.temperature is not None:
            payload["temperature"] = req.temperature

        if req.system:
            if self._enable_prompt_caching:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": req.system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = req.system

        if req.tools:
            tools_payload: list[dict[str, Any]] = []
            last_idx = len(req.tools) - 1
            for idx, tool in enumerate(req.tools):
                entry: dict[str, Any] = {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                if self._enable_prompt_caching and idx == last_idx:
                    entry["cache_control"] = {"type": "ephemeral"}
                tools_payload.append(entry)
            payload["tools"] = tools_payload

        return payload

    def _convert_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        """Converts the internal conversation history into the format required by Anthropic."""
        out: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "tool":
                tool_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": msg.content if isinstance(msg.content, str) else str(msg.content),
                }
                if msg.is_error:
                    tool_block["is_error"] = True

                # Merge adjacent tool responses into a single message with the "user" role
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(tool_block)
                else:
                    out.append({"role": "user", "content": [tool_block]})
                continue

            if isinstance(msg.content, str):
                out.append({"role": msg.role, "content": msg.content})
                continue

            blocks: list[dict[str, Any]] = []
            for part in msg.content:
                if isinstance(part, TextPart):
                    blocks.append({"type": "text", "text": part.text})
                elif isinstance(part, ToolUsePart):
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": part.id,
                            "name": part.name,
                            "input": part.input,
                        }
                    )
                elif isinstance(part, ToolResultPart):
                    tb: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": part.tool_use_id,
                        "content": part.content,
                    }
                    if part.is_error:
                        tb["is_error"] = True
                    blocks.append(tb)
            out.append({"role": msg.role, "content": blocks})

        return out
