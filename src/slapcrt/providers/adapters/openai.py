"""
Adapter `OpenAIProvider` — support for the OpenAI Chat Completions API (`/v1/chat/completions`) over SSE.

How does tool-call assembly work in an OpenAI stream?
In the OpenAI protocol the response arrives in many small `choices[0].delta.tool_calls` chunks.
The first chunk contains `index`, `id` and `function.name`, while subsequent chunks contain only `index`
and a few characters of the `function.arguments` field. We buffer them in the `pending_tools[index]` dict
and, after receiving `data: [DONE]`, we parse the completed JSON and emit `ToolUseBlock` objects.
"""

from __future__ import annotations

import json
import math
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


class OpenAIProvider:
    """Streaming adapter for OpenAI and all servers compatible with the OpenAI standard."""

    def __init__(
        self,
        api_key: str | None = None,
        provider_id: str = "openai",
        base_url: str = "https://api.openai.com/v1",
        extra_headers: dict[str, str] | None = None,
        include_stream_usage: bool = True,
        require_api_key: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if require_api_key and not api_key:
            raise ValueError("OpenAIProvider wymaga niepustego klucza api_key")
        self._id = provider_id
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._extra_headers = dict(extra_headers or {})
        self._include_stream_usage = include_stream_usage
        self._transport = transport

    @property
    def id(self) -> str:
        return self._id

    def count_tokens(self, text: str) -> int:
        return estimate_token_count(text)

    async def stream(
        self, req: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamBlock]:
        """Sends a POST `/chat/completions` request with `stream=True` and decodes the response blocks."""
        payload = self._build_payload(req)
        headers: dict[str, str] = {
            "content-type": "application/json",
            **self._extra_headers,
        }
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"

        async with httpx.AsyncClient(transport=self._transport, timeout=120.0) as client:
            async with client.stream(
                "POST", f"{self._base_url}/chat/completions", headers=headers, json=payload
            ) as response:
                if response.status_code >= 400:
                    err_body = (await response.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"OpenAI-compatible API error ({response.status_code}): {err_body}"
                    )

                pending_tools: dict[int, dict[str, str]] = {}
                usage_block: UsageBlock | None = None
                output_chars = 0

                async for evt in parse_sse_stream(response.aiter_bytes(), signal):
                    if not evt.data:
                        continue
                    if evt.data == "[DONE]":
                        break

                    chunk: dict[str, Any] = json.loads(evt.data)
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}

                        # 1. Plain text streamed token by token
                        content_text = delta.get("content")
                        if isinstance(content_text, str) and content_text:
                            output_chars += len(content_text)
                            yield TextBlock(text=content_text)

                        # 2. Tool-call fragments (`tool_calls`)
                        tool_calls = delta.get("tool_calls")
                        if isinstance(tool_calls, list):
                            for tc in tool_calls:
                                idx = int(tc.get("index", 0))
                                fn = tc.get("function") or {}
                                if idx not in pending_tools:
                                    pending_tools[idx] = {
                                        "id": str(tc.get("id") or f"call_{idx}"),
                                        "name": str(fn.get("name") or ""),
                                        "args_buf": "",
                                    }
                                else:
                                    if tc.get("id"):
                                        pending_tools[idx]["id"] = str(tc["id"])
                                    if fn.get("name"):
                                        pending_tools[idx]["name"] += str(fn["name"])

                                if isinstance(fn.get("arguments"), str):
                                    pending_tools[idx]["args_buf"] += fn["arguments"]

                    # 3. Token usage information (often arrives in the last chunk before [DONE])
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        usage_block = UsageBlock(
                            input_tokens=int(usage.get("prompt_tokens", 0)),
                            output_tokens=int(usage.get("completion_tokens", 0)),
                        )

                # After the stream ends, we emit all assembled tool calls in index order
                for idx in sorted(pending_tools.keys()):
                    t = pending_tools[idx]
                    raw_args = t["args_buf"].strip()
                    output_chars += len(raw_args) + len(t["name"])
                    parsed_args = json.loads(raw_args) if raw_args else {}
                    yield ToolUseBlock(id=t["id"], name=t["name"], input=parsed_args)

                if usage_block is not None:
                    yield usage_block
                else:
                    # Fallback for OpenAI-compatible servers (e.g. Ollama / proxies) that omit the `usage` field
                    serialized_in = str(req.messages) + (req.system or "")
                    yield UsageBlock(
                        input_tokens=self.count_tokens(serialized_in),
                        output_tokens=max(1, math.ceil(output_chars / 4)),
                    )

    def _build_payload(self, req: ChatRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": req.model,
            "messages": self._convert_messages(req.system, req.messages),
            "stream": True,
        }
        if self._include_stream_usage:
            payload["stream_options"] = {"include_usage": True}
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.reasoning_effort is not None:
            payload["reasoning_effort"] = req.reasoning_effort
        if req.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in req.tools
            ]
        return payload

    def _convert_messages(
        self, system: str | None, messages: list[ChatMessage]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})

        for msg in messages:
            if msg.role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content if isinstance(msg.content, str) else str(msg.content),
                    }
                )
                continue

            if isinstance(msg.content, str):
                out.append({"role": msg.role, "content": msg.content})
                continue

            if msg.role == "assistant":
                text_str = "".join(p.text for p in msg.content if isinstance(p, TextPart))
                tool_uses = [p for p in msg.content if isinstance(p, ToolUsePart)]
                assistant_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": text_str if text_str else None,
                }
                if tool_uses:
                    assistant_obj["tool_calls"] = [
                        {
                            "id": tu.id,
                            "type": "function",
                            "function": {
                                "name": tu.name,
                                "arguments": json.dumps(tu.input),
                            },
                        }
                        for tu in tool_uses
                    ]
                out.append(assistant_obj)
                continue

            # User message with composite parts
            user_texts = "\n".join(p.text for p in msg.content if isinstance(p, TextPart))
            if user_texts:
                out.append({"role": "user", "content": user_texts})
            for part in msg.content:
                if isinstance(part, ToolResultPart):
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": part.tool_use_id,
                            "content": part.content,
                        }
                    )

        return out
