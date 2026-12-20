"""
Module `slapcrt.core.context` — context-window budget management and safe compaction (`ContextManager`).

Solves two silent killers of production agents:
1. **Context drift (losing the goal after 15+ turns):** During compaction we ALWAYS keep the first
   user message (`messages[0]`), so the agent never forgets the original task!
2. **Orphaned `tool_result` blocks:** The Anthropic and OpenAI APIs reject the request with HTTP 400 if
   truncating the history separates an `assistant` message (containing `tool_use`) from its matching
   `tool` message (containing `tool_result`). The loop `while cut_index > 1 and messages[cut_index].role == "tool"`
   moves the cut point back so that an orphaned tool result is NEVER left behind!
"""

from __future__ import annotations

from collections.abc import Callable

from ..providers.types import ChatMessage, ToolUsePart, estimate_token_count
from .memory import MemoryStore


class ContextManager:
    """Watches the context window size, trims giant tool results and compacts old turns."""

    def __init__(
        self,
        memory_store: MemoryStore | None = None,
        compaction_threshold_tokens: int = 40_000,
        keep_recent_messages: int = 6,
        max_tool_output_chars: int = 12_000,
        on_pre_compact: Callable[[], None] | None = None,
    ) -> None:
        self._memory_store = memory_store
        self._compaction_threshold_tokens = compaction_threshold_tokens
        self._keep_recent_messages = keep_recent_messages
        self._max_tool_output_chars = max_tool_output_chars
        self._on_pre_compact = on_pre_compact
        self._compaction_count = 0

    @property
    def compaction_count(self) -> int:
        return self._compaction_count

    def inject_memory(self, system_prompt: str | None = None) -> str | None:
        """Appends a concise table of contents from `MEMORY.md` (if it exists) to the system prompt."""
        index_text = self._memory_store.load_index().strip() if self._memory_store else ""
        if not index_text:
            return system_prompt
        mem_section = (
            "## Persistent Project Memory Index (read details on demand via `memory_read_topic`)\n"
            f"{index_text}"
        )
        return f"{system_prompt}\n\n{mem_section}" if system_prompt else mem_section

    def track_usage(self, messages: list[ChatMessage], system_prompt: str | None = None) -> int:
        total = estimate_token_count(system_prompt or "")
        for msg in messages:
            if isinstance(msg.content, str):
                total += estimate_token_count(msg.content)
            else:
                total += estimate_token_count(str(msg.content))
        return total

    def prepare_messages(
        self, messages: list[ChatMessage], system_prompt: str | None = None
    ) -> tuple[list[ChatMessage], str | None]:
        """Prepares the messages and system prompt before sending them to the `ModelProvider`."""
        system = self.inject_memory(system_prompt)
        trimmed = [self._truncate_oversized_tool_output(m) for m in messages]

        estimated = self.track_usage(trimmed, system)
        if estimated <= self._compaction_threshold_tokens:
            return trimmed, system

        return self.compact(trimmed), system

    def compact(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Replaces the middle part of a long history with a concise summary."""
        if len(messages) <= self._keep_recent_messages + 2:
            return messages

        if self._on_pre_compact is not None:
            self._on_pre_compact()
        self._compaction_count += 1

        first_msg = messages[0]
        cut_index = max(1, len(messages) - self._keep_recent_messages)

        # Never start the preserved tail with a "tool" role message (orphaned tool_result!)
        while cut_index > 1 and messages[cut_index].role == "tool":
            cut_index -= 1

        if cut_index <= 1:
            return messages

        middle = messages[1:cut_index]
        tail = messages[cut_index:]

        bullets: list[str] = []
        for msg in middle:
            if msg.role == "tool":
                status = "ERR" if msg.is_error else "OK"
                preview = " ".join(str(msg.content).split())[:120]
                bullets.append(f"- tool {msg.tool_name} ({status}): {preview}")
            elif isinstance(msg.content, str) and msg.content.strip():
                preview = " ".join(msg.content.split())[:140]
                bullets.append(f"- {msg.role}: {preview}")
            elif isinstance(msg.content, list):
                tool_names = [p.name for p in msg.content if isinstance(p, ToolUsePart)]
                if tool_names:
                    bullets.append(f"- assistant invoked: {', '.join(tool_names)}")

        summary_msg = ChatMessage(
            role="user",
            content="\n".join(
                [
                    "[COMPACTED SESSION HISTORY — earlier turns summarized to preserve context budget]",
                    *bullets[-25:],
                ]
            ),
        )
        return [first_msg, summary_msg, *tail]

    def _truncate_oversized_tool_output(self, msg: ChatMessage) -> ChatMessage:
        if (
            msg.role != "tool"
            or not isinstance(msg.content, str)
            or len(msg.content) <= self._max_tool_output_chars
        ):
            return msg

        half = self._max_tool_output_chars // 2
        omitted = len(msg.content) - self._max_tool_output_chars
        truncated = (
            f"{msg.content[:half]}"
            f"\n... [truncated {omitted} chars by ContextManager] ...\n"
            f"{msg.content[-half:]}"
        )
        return ChatMessage(
            role="tool",
            content=truncated,
            tool_call_id=msg.tool_call_id,
            tool_name=msg.tool_name,
            is_error=msg.is_error,
        )
