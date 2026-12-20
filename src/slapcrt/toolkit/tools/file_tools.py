"""
File operation tools: `read_file`, `write_file`, `edit_file`.

Includes two critical protections derived from user reports:
1. `write_file` rejects lazy overwrites of existing large files (>= 20 lines) with `"..."` placeholders.
2. `edit_file` requires an exact, unambiguous match of `oldText` (automatically handling
   CRLF vs LF line-ending differences on Windows) and refuses edits with multiple matches unless `replaceAll=True`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..sandbox import resolve_sandboxed_path
from ..tool import Tool, ToolContext, ToolExecutionOutput


class ReadFileInput(BaseModel):
    path: str = Field(description="Relative or workspace path to the file to read")
    startLine: int | None = Field(default=None, description="Optional 1-based start line")
    endLine: int | None = Field(default=None, description="Optional 1-based inclusive end line")


class WriteFileInput(BaseModel):
    path: str = Field(description="Relative path of the file to write")
    content: str = Field(description="Complete file contents to write")


class EditFileInput(BaseModel):
    path: str = Field(description="Relative path of the file to edit")
    oldText: str = Field(description="Exact existing text to replace")
    newText: str = Field(description="New text to insert in place of oldText")
    replaceAll: bool | None = Field(default=None, description="Replace all occurrences when true")


def create_read_file_tool() -> Tool[Any]:
    async def _execute(inp: ReadFileInput, ctx: ToolContext) -> ToolExecutionOutput:
        target = resolve_sandboxed_path(ctx.cwd, inp.path)
        raw = target.read_text(encoding="utf-8")
        if inp.startLine is None and inp.endLine is None:
            return ToolExecutionOutput(output=raw)
        lines = raw.splitlines()
        start = max(1, inp.startLine or 1)
        end = min(len(lines), inp.endLine or len(lines))
        return ToolExecutionOutput(output="\n".join(lines[start - 1 : end]))

    return Tool(
        name="read_file",
        description="Read UTF-8 text from a file inside the workspace.",
        schema=ReadFileInput,
        is_concurrency_safe=lambda _inp: True,
        execute=_execute,
    )


def create_write_file_tool() -> Tool[Any]:
    async def _execute(inp: WriteFileInput, ctx: ToolContext) -> ToolExecutionOutput:
        target = resolve_sandboxed_path(ctx.cwd, inp.path)

        # Block destructive overwrites of an existing file with lazy model shortcuts ("...")
        if target.exists() and target.is_file():
            existing_lines = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            trimmed = inp.content.strip()
            if existing_lines >= 20 and (
                trimmed == "..." or "// ... rest of file" in trimmed or len(trimmed) < 15
            ):
                return ToolExecutionOutput(
                    output=(
                        f'Refusing destructive lazy overwrite of "{inp.path}" '
                        f"({existing_lines} existing lines). Provide complete code or use edit_file."
                    ),
                    is_error=True,
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(inp.content, encoding="utf-8")
        byte_len = len(inp.content.encode("utf-8"))
        return ToolExecutionOutput(output=f"Wrote {byte_len} bytes to {inp.path}")

    return Tool(
        name="write_file",
        description="Create or overwrite a UTF-8 file inside the workspace.",
        schema=WriteFileInput,
        is_concurrency_safe=lambda _inp: False,
        execute=_execute,
    )


def create_edit_file_tool() -> Tool[Any]:
    async def _execute(inp: EditFileInput, ctx: ToolContext) -> ToolExecutionOutput:
        if not inp.oldText:
            return ToolExecutionOutput(output="oldText must not be empty.", is_error=True)
        if inp.oldText == inp.newText:
            return ToolExecutionOutput(
                output="oldText and newText are identical; no changes made.", is_error=True
            )

        target = resolve_sandboxed_path(ctx.cwd, inp.path)
        # Read with `newline=""` to preserve original CRLF/LF line endings in the edited file
        with target.open("r", encoding="utf-8", newline="") as f:
            raw = f.read()

        uses_crlf = "\r\n" in raw
        search_target = inp.oldText
        replacement = inp.newText

        if search_target not in raw and uses_crlf and "\r\n" not in search_target:
            crlf_candidate = search_target.replace("\n", "\r\n")
            if crlf_candidate in raw:
                search_target = crlf_candidate
                replacement = replacement.replace("\r\n", "\n").replace("\n", "\r\n")

        occurrences = raw.count(search_target)
        if occurrences == 0:
            return ToolExecutionOutput(
                output=f'oldText not found in "{inp.path}". Read the file first to get exact lines.',
                is_error=True,
            )

        if occurrences > 1 and not inp.replaceAll:
            return ToolExecutionOutput(
                output=(
                    f'oldText matched {occurrences} occurrences in "{inp.path}". '
                    "Provide more surrounding context or set replaceAll: true."
                ),
                is_error=True,
            )

        updated = (
            raw.replace(search_target, replacement)
            if inp.replaceAll
            else raw.replace(search_target, replacement, 1)
        )
        with target.open("w", encoding="utf-8", newline="") as f:
            f.write(updated)

        count_replaced = occurrences if inp.replaceAll else 1
        suffix = "s" if count_replaced > 1 else ""
        return ToolExecutionOutput(
            output=f'Edited "{inp.path}" ({count_replaced} replacement{suffix}).'
        )

    return Tool(
        name="edit_file",
        description="Replace exact text inside an existing workspace file.",
        schema=EditFileInput,
        is_concurrency_safe=lambda _inp: False,
        execute=_execute,
    )
