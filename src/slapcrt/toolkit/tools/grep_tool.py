"""
Tool `grep` — fast regex search across workspace text files.
Marked `is_concurrency_safe=True` so multiple searches can run in parallel.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..sandbox import resolve_sandboxed_path
from ..tool import Tool, ToolContext, ToolExecutionOutput

IGNORED_DIRS = {"node_modules", ".git", "dist", ".slapcrt", "coverage", "__pycache__", ".venv"}


class GrepInput(BaseModel):
    pattern: str = Field(description="Regular expression or literal string to search for")
    subpath: str | None = Field(
        default=None, description="Optional relative subdirectory or file to search in"
    )
    caseInsensitive: bool | None = Field(
        default=None, description="Case-insensitive search when true"
    )
    maxMatches: int | None = Field(
        default=None, description="Maximum matches to return (default 50)"
    )


def create_grep_tool() -> Tool[Any]:
    async def _execute(inp: GrepInput, ctx: ToolContext) -> ToolExecutionOutput:
        root = (
            resolve_sandboxed_path(ctx.cwd, inp.subpath)
            if inp.subpath
            else Path(ctx.cwd).resolve()
        )
        flags = re.IGNORECASE if inp.caseInsensitive else 0
        try:
            regex = re.compile(inp.pattern, flags)
        except re.error:
            regex = re.compile(re.escape(inp.pattern), flags)

        max_matches = max(1, min(200, inp.maxMatches or 50))
        matches: list[str] = []
        base_cwd = Path(ctx.cwd).resolve()

        def _walk(path: Path) -> None:
            if ctx.signal.aborted or len(matches) >= max_matches:
                return
            if path.is_dir():
                for child in sorted(path.iterdir()):
                    if len(matches) >= max_matches:
                        break
                    if child.is_dir() and child.name in IGNORED_DIRS:
                        continue
                    _walk(child)
                return

            if not path.is_file() or path.stat().st_size > 1024 * 1024:
                return
            raw_bytes = path.read_bytes()
            if b"\x00" in raw_bytes:
                return  # Skip binary files

            text = raw_bytes.decode("utf-8", errors="replace")
            rel = path.relative_to(base_cwd).as_posix()
            for idx, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{idx}: {line}")
                    if len(matches) >= max_matches:
                        break

        _walk(root)
        if not matches:
            return ToolExecutionOutput(output="No matches found.")
        return ToolExecutionOutput(output="\n".join(matches))

    return Tool(
        name="grep",
        description="Search for a regex or text pattern across workspace files.",
        schema=GrepInput,
        is_concurrency_safe=lambda _inp: True,
        execute=_execute,
    )
