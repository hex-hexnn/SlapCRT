"""
Module `slapcrt.core.memory` — institutional project memory outside the context window (`MemoryStore`).

Why do we split memory into an index `MEMORY.md` + a `topics/<slug>.md` directory?
Instead of dumping thousands of lines of old notes into every LLM request:
1. `MEMORY.md` holds only a concise, size-limited table of contents (max. 80 lines / 4000 chars),
   which `ContextManager` injects into the `system` prompt.
2. When the agent needs details, e.g. about the database, it calls the `memory_read_topic("database")` tool itself.
3. When it discovers an important architectural convention, it writes it to disk via `memory_save_fact(...)`,
   so the knowledge survives closing the terminal and later sessions!
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..toolkit.tool import Tool, ToolContext, ToolExecutionOutput

SLUG_RE = re.compile(r"[^a-z0-9_-]+")


class MemoryReadInput(BaseModel):
    topic: str = Field(description="Topic slug from MEMORY.md index to read in full")


class MemorySaveInput(BaseModel):
    topic: str = Field(description="Topic name/slug (e.g. 'architecture', 'auth', 'conventions')")
    fact: str = Field(description="Concise architectural fact, decision, or convention to persist")
    summary: str | None = Field(
        default=None, description="Optional 1-line index summary for MEMORY.md"
    )


def _slugify_topic(name: str) -> str:
    slug = SLUG_RE.sub("-", name.lower().strip()).strip("-")
    return slug or "general"


class MemoryStore:
    """Persistent store of project knowledge based on Markdown files."""

    def __init__(
        self,
        base_dir: str | Path,
        max_index_lines: int = 80,
        max_index_chars: int = 4000,
    ) -> None:
        self._base_dir = Path(base_dir)
        self._index_path = self._base_dir / "MEMORY.md"
        self._topics_dir = self._base_dir / "topics"
        self._max_index_lines = max_index_lines
        self._max_index_chars = max_index_chars

    def load_index(self) -> str:
        if not self._index_path.exists():
            return ""
        raw = self._index_path.read_text(encoding="utf-8")
        lines = raw.splitlines()[: self._max_index_lines]
        return "\n".join(lines)[: self._max_index_chars]

    def list_topics(self) -> list[str]:
        if not self._topics_dir.exists():
            return []
        return sorted(p.stem for p in self._topics_dir.glob("*.md"))

    def read_topic(self, topic_name: str) -> str:
        slug = _slugify_topic(topic_name)
        topic_path = self._topics_dir / f"{slug}.md"
        if not topic_path.exists():
            available = ", ".join(self.list_topics())
            return f'Topic "{slug}" not found. Available topics: [{available}]'
        return topic_path.read_text(encoding="utf-8")

    def append(self, topic_name: str, fact: str, summary: str | None = None) -> str:
        self._topics_dir.mkdir(parents=True, exist_ok=True)
        slug = _slugify_topic(topic_name)
        topic_path = self._topics_dir / f"{slug}.md"

        header = "" if topic_path.exists() else f"# {topic_name}\n\n"
        entry = f"- {fact.strip()}\n"
        with topic_path.open("a", encoding="utf-8") as f:
            f.write(header + entry)

        self._upsert_index_entry(slug, summary or fact.strip()[:100])
        return slug

    def _upsert_index_entry(self, slug: str, summary: str) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)
        clean_summary = " ".join(summary.splitlines()).strip()
        prefix = f"- [{slug}](topics/{slug}.md):"
        new_line = f"{prefix} {clean_summary}"

        if self._index_path.exists():
            lines = [
                ln for ln in self._index_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
        else:
            lines = ["# Project Memory Index"]

        existing_idx = next((i for i, ln in enumerate(lines) if ln.startswith(prefix)), None)
        if existing_idx is not None:
            lines[existing_idx] = new_line
        else:
            lines.append(new_line)

        if len(lines) > self._max_index_lines:
            head = lines[0] if lines else "# Project Memory Index"
            lines = [head, *lines[-(self._max_index_lines - 1) :]]

        self._index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_memory_tools(store: MemoryStore) -> list[Tool[Any]]:
    """Returns the pair of tools `memory_read_topic` and `memory_save_fact`."""

    async def _read(inp: MemoryReadInput, _ctx: ToolContext) -> ToolExecutionOutput:
        return ToolExecutionOutput(output=store.read_topic(inp.topic))

    async def _save(inp: MemorySaveInput, _ctx: ToolContext) -> ToolExecutionOutput:
        slug = store.append(inp.topic, inp.fact, inp.summary)
        return ToolExecutionOutput(output=f'Saved fact under topic "{slug}".')

    return [
        Tool(
            name="memory_read_topic",
            description="Read detailed institutional memory for a specific topic from disk.",
            schema=MemoryReadInput,
            is_concurrency_safe=lambda _inp: True,
            execute=_read,
            deferred=True,
            category="memory",
        ),
        Tool(
            name="memory_save_fact",
            description="Persist an architectural fact or user preference outside the context window.",
            schema=MemorySaveInput,
            is_concurrency_safe=lambda _inp: False,
            execute=_save,
            deferred=True,
            category="memory",
        ),
    ]
