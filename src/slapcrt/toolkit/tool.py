"""
Module `slapcrt.toolkit.tool` — built-in tool definition with Pydantic v2 validation.

Uses `Pydantic v2` (`BaseModel`) to:
- automatically validate arguments supplied by the LLM (`schema.model_validate(raw_dict)`),
- automatically generate the JSON Schema (`pydantic_to_json_schema(schema)`) sent in the prompt.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ..providers.types import AbortSignal


@dataclass(slots=True)
class ToolContext:
    """Execution context passed to every tool (working directory + abort signal)."""

    cwd: str
    signal: AbortSignal


@dataclass(slots=True)
class ToolExecutionOutput:
    """Standard result returned by any tool's `execute` function."""

    output: str
    is_error: bool = False
    abort_siblings: bool = False
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class Tool[TInput: BaseModel]:
    """
    Complete tool definition in the harness:
    - `name`: unique name visible to the LLM (e.g., `"read_file"`),
    - `description`: short instruction telling the model when and how to use the tool,
    - `schema`: Pydantic `BaseModel` class describing and validating arguments,
    - `is_concurrency_safe`: predicate telling the executor whether the call can safely run
      in parallel with other reads (e.g., `read_file`, `grep`, `git status` -> `True`, `write_file` -> `False`),
    - `execute`: async function performing the actual operation,
    - `input_json_schema`: optional raw JSON Schema (used by MCP tools to pass schemas 1:1).
    """

    name: str
    description: str
    schema: type[TInput]
    is_concurrency_safe: Callable[[TInput], bool]
    execute: Callable[[TInput, ToolContext], Awaitable[ToolExecutionOutput]]
    input_json_schema: dict[str, Any] | None = None
    deferred: bool = False
    category: str = "core"


def pydantic_to_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """
    Converts a Pydantic model into a clean JSON Schema object for the Anthropic / OpenAI API
    (stripping redundant `title` fields that waste context-window tokens).
    """
    raw = model_cls.model_json_schema()
    raw.pop("title", None)
    if "properties" in raw and isinstance(raw["properties"], dict):
        for prop in raw["properties"].values():
            if isinstance(prop, dict):
                prop.pop("title", None)
    raw.setdefault("type", "object")
    return raw
