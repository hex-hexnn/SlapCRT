"""
Module `slapcrt.core.context` — context-window budget management, observability, and hybrid compaction.

Solves three silent killers of production coding agents:
1. **Context drift (losing the goal after 15+ turns):** Compaction ALWAYS preserves `messages[0]`,
   so the agent never forgets the original user task.
2. **Orphaned `tool_result` blocks:** Anthropic/OpenAI APIs reject requests with HTTP 400 if
   truncating history separates an `assistant` (`tool_use`) message from its matching `tool`
   (`tool_result`) message. `cut_index` walks back so an orphaned tool result is never left behind.
3. **Opaque context bloat:** `get_breakdown(...)` reports exact estimated tokens spent on
   system prompt, memory index, tool schemas, and message history, while hybrid compaction produces
   a structured summary (modified files, recent errors, actions) with optional cheap-LLM semantic
   summarization and automatic fallback.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from ..providers.types import (
    ChatMessage,
    ChatRequest,
    ModelProvider,
    TextBlock,
    ToolSpec,
    ToolUsePart,
    estimate_token_count,
)
from .memory import MemoryStore


@dataclass(slots=True)
class ContextBreakdown:
    """Estimated token budget breakdown across all context window layers."""

    system_tokens: int
    memory_tokens: int
    tools_tokens: int
    history_tokens: int
    total_tokens: int
    threshold_tokens: int
    compaction_count: int
    unlocked_tools: list[str] = field(default_factory=list)


class ContextManager:
    """Watches context window size, trims oversized tool outputs, and compacts old turns."""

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

    def track_usage(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        tool_specs: list[ToolSpec] | None = None,
    ) -> int:
        total = estimate_token_count(system_prompt or "")
        for msg in messages:
            if isinstance(msg.content, str):
                total += estimate_token_count(msg.content)
            else:
                total += estimate_token_count(str(msg.content))
        if tool_specs:
            total += self._estimate_tools_tokens(tool_specs)
        return total

    def get_breakdown(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        tool_specs: list[ToolSpec] | None = None,
        unlocked_tools: list[str] | None = None,
    ) -> ContextBreakdown:
        """Returns a per-layer token budget breakdown for `/context` and observability."""
        sys_tok = estimate_token_count(system_prompt or "")
        mem_text = self._memory_store.load_index().strip() if self._memory_store else ""
        mem_tok = estimate_token_count(mem_text)
        tools_tok = self._estimate_tools_tokens(tool_specs or [])
        hist_tok = 0
        for msg in messages:
            hist_tok += estimate_token_count(
                msg.content if isinstance(msg.content, str) else str(msg.content)
            )
        return ContextBreakdown(
            system_tokens=sys_tok,
            memory_tokens=mem_tok,
            tools_tokens=tools_tok,
            history_tokens=hist_tok,
            total_tokens=sys_tok + mem_tok + tools_tok + hist_tok,
            threshold_tokens=self._compaction_threshold_tokens,
            compaction_count=self._compaction_count,
            unlocked_tools=list(unlocked_tools or []),
        )

    def prepare_messages(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        tool_specs: list[ToolSpec] | None = None,
    ) -> tuple[list[ChatMessage], str | None]:
        """Synchronous preparation (used by unit tests and simple callers)."""
        system = self.inject_memory(system_prompt)
        trimmed = [self._truncate_oversized_tool_output(m) for m in messages]

        estimated = self.track_usage(trimmed, system, tool_specs)
        if estimated <= self._compaction_threshold_tokens:
            return trimmed, system

        return self.compact(trimmed), system

    async def prepare_messages_async(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        tool_specs: list[ToolSpec] | None = None,
        summarizer_provider: ModelProvider | None = None,
        summarizer_model: str | None = None,
    ) -> tuple[list[ChatMessage], str | None, tuple[int, int] | None]:
        """Async preparation supporting optional cheap-LLM semantic summarization.

        Returns `(prepared_messages, system_prompt, compaction_stats)` where
        `compaction_stats` is `(tokens_before, tokens_after)` if compaction ran, else `None`.
        """
        system = self.inject_memory(system_prompt)
        trimmed = [self._truncate_oversized_tool_output(m) for m in messages]

        estimated = self.track_usage(trimmed, system, tool_specs)
        if estimated <= self._compaction_threshold_tokens:
            return trimmed, system, None

        compacted, before_tok, after_tok = await self.compact_async(
            trimmed,
            summarizer_provider=summarizer_provider,
            summarizer_model=summarizer_model,
        )
        if compacted is trimmed:
            return trimmed, system, None
        return compacted, system, (before_tok, after_tok)

    def compact(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Synchronously compacts the middle of a long history using structured extraction."""
        split = self._split_for_compaction(messages)
        if split is None:
            return messages
        first_msg, middle, tail = split
        if self._on_pre_compact is not None:
            self._on_pre_compact()
        self._compaction_count += 1
        summary_text = self._build_structured_summary(middle)
        return [first_msg, ChatMessage(role="user", content=summary_text), *tail]

    async def compact_async(
        self,
        messages: list[ChatMessage],
        summarizer_provider: ModelProvider | None = None,
        summarizer_model: str | None = None,
    ) -> tuple[list[ChatMessage], int, int]:
        """Compacts history via optional cheap-LLM summarizer with automatic structured fallback."""
        before_tok = self.track_usage(messages)
        split = self._split_for_compaction(messages)
        if split is None:
            return messages, before_tok, before_tok

        first_msg, middle, tail = split
        if self._on_pre_compact is not None:
            self._on_pre_compact()
        self._compaction_count += 1

        structured = self._build_structured_summary(middle)
        summary_text = structured

        if summarizer_provider is not None and summarizer_model:
            semantic = await self._try_llm_summarize(
                structured, summarizer_provider, summarizer_model
            )
            if semantic:
                summary_text = (
                    "[COMPACTED SESSION HISTORY — semantic summary]\n"
                    f"{semantic}\n\n{structured}"
                )

        compacted = [first_msg, ChatMessage(role="user", content=summary_text), *tail]
        after_tok = self.track_usage(compacted)
        return compacted, before_tok, after_tok

    def _split_for_compaction(
        self, messages: list[ChatMessage]
    ) -> tuple[ChatMessage, list[ChatMessage], list[ChatMessage]] | None:
        if len(messages) <= self._keep_recent_messages + 2:
            return None

        first_msg = messages[0]
        cut_index = max(1, len(messages) - self._keep_recent_messages)

        # Never start the preserved tail with a "tool" role message (orphaned tool_result!)
        while cut_index > 1 and messages[cut_index].role == "tool":
            cut_index -= 1

        if cut_index <= 1:
            return None

        return first_msg, messages[1:cut_index], messages[cut_index:]

    def _build_structured_summary(self, middle: list[ChatMessage]) -> str:
        """Builds a zero-cost structured summary: modified files, errors, and key actions."""
        modified_files: list[str] = []
        errors: list[str] = []
        actions: list[str] = []

        for msg in middle:
            if msg.role == "tool":
                preview = " ".join(str(msg.content).split())[:130]
                if msg.is_error:
                    errors.append(f"- {msg.tool_name}: {preview}")
                else:
                    actions.append(f"- tool {msg.tool_name} (OK): {preview}")
            elif isinstance(msg.content, str) and msg.content.strip():
                preview = " ".join(msg.content.split())[:140]
                actions.append(f"- {msg.role}: {preview}")
            elif isinstance(msg.content, list):
                tool_names: list[str] = []
                for part in msg.content:
                    if isinstance(part, ToolUsePart):
                        tool_names.append(part.name)
                        if part.name in ("write_file", "edit_file") and isinstance(
                            part.input.get("path"), str
                        ):
                            path_val = part.input["path"]
                            if path_val not in modified_files:
                                modified_files.append(path_val)
                if tool_names:
                    actions.append(f"- assistant invoked: {', '.join(tool_names)}")

        sections = [
            "[COMPACTED SESSION HISTORY — earlier turns summarized to preserve context budget]"
        ]
        if modified_files:
            sections.append("Modified files: " + ", ".join(modified_files[:15]))
        if errors:
            sections.append("Errors / Failed checks:\n" + "\n".join(errors[-8:]))
        if actions:
            sections.append("Key actions:\n" + "\n".join(actions[-20:]))
        return "\n\n".join(sections)

    async def _try_llm_summarize(
        self,
        structured_notes: str,
        provider: ModelProvider,
        model: str,
    ) -> str | None:
        try:
            req = ChatRequest(
                model=model,
                system=(
                    "Summarize these earlier coding-agent session notes into 3-5 concise bullet "
                    "points preserving file paths, bug findings, and remaining work."
                ),
                messages=[ChatMessage(role="user", content=structured_notes[:6000])],
                temperature=0.1,
                max_tokens=220,
            )
            chunks: list[str] = []
            async for block in provider.stream(req):
                if isinstance(block, TextBlock):
                    chunks.append(block.text)
            text = "".join(chunks).strip()
            return text or None
        except Exception:
            return None

    @staticmethod
    def _estimate_tools_tokens(tool_specs: list[ToolSpec]) -> int:
        if not tool_specs:
            return 0
        raw = json.dumps(
            [
                {"name": s.name, "description": s.description, "input_schema": s.input_schema}
                for s in tool_specs
            ],
            separators=(",", ":"),
        )
        return estimate_token_count(raw)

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
