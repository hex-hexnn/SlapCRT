"""
Module `slapcrt.providers.sse` — a Server-Sent Events (SSE) stream parser.

Both Anthropic and OpenAI / Cheaper Inference / Ollama send streaming responses
in the SSE text format, where consecutive events are separated by an empty line:

    event: content_block_delta
    data: {"type": "content_block_delta", ...}

This async generator buffers the incoming bytes from the HTTP stream, splits them into lines
and assembles complete `SseEvent` objects, checking the `AbortSignal` abort signal along the way.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass

from .types import AbortSignal


@dataclass(slots=True)
class SseEvent:
    """A single event read from a Server-Sent Events stream."""

    data: str
    event: str | None = None


async def parse_sse_stream(
    byte_chunks: AsyncIterable[bytes],
    signal: AbortSignal | None = None,
) -> AsyncIterator[SseEvent]:
    """
    Reads an asynchronous byte stream (e.g. `response.aiter_bytes()` from `httpx`)
    and yields decoded SSE events as they arrive.
    """
    buffer = ""
    current_event: str | None = None
    data_lines: list[str] = []

    async for chunk in byte_chunks:
        if signal is not None:
            signal.raise_if_aborted()

        buffer += chunk.decode("utf-8", errors="replace")
        # We split the buffer on newline characters, but leave the last (potentially incomplete)
        # fragment in `buffer` for the next chunk of bytes from the network.
        lines = buffer.splitlines(keepends=True)
        if lines and not (lines[-1].endswith("\n") or lines[-1].endswith("\r")):
            buffer = lines.pop()
        else:
            buffer = ""

        for raw_line in lines:
            line = raw_line.rstrip("\r\n")

            # An empty line in the SSE protocol marks the end of the current event -> emit it!
            if line == "":
                if data_lines:
                    yield SseEvent(data="\n".join(data_lines), event=current_event)
                    data_lines = []
                current_event = None
                continue

            # Lines starting with a colon are keep-alive comments in SSE — we ignore them.
            if line.startswith(":"):
                continue

            if line.startswith("event:"):
                current_event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

    # Flush a possible last event if the server closed the stream without a trailing empty line
    tail = buffer.strip()
    if tail.startswith("data:"):
        data_lines.append(tail[5:].lstrip())
    if data_lines:
        yield SseEvent(data="\n".join(data_lines), event=current_event)
