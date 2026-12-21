"""
Module `slapcrt.toolkit.mcp_bridge` — a Model Context Protocol (MCP) tool bridge to `ToolExecutor`.

How does the MCP integration work in SlapCRT?
MCP serves as a tool extensibility layer (e.g. an external GitHub, Postgres or Linear server).
`McpToolBridge` fetches the tool list from the MCP server (`list_tools`) and wraps each tool in our
native `Tool` object named `mcp__<server_name>__<tool_name>`:
- the raw `inputSchema` from the MCP server is passed losslessly to the LLM via `input_json_schema`,
- calls go through the same deterministic `PolicyEngine` (e.g. you can block `mcp__github__delete_repo`!).
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from .tool import Tool, ToolContext, ToolExecutionOutput


class McpClientLike(Protocol):
    """Minimal MCP client protocol (supports both real MCP SDK clients and lightweight mocks in tests)."""

    async def list_tools(self) -> dict[str, Any]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...

    async def close(self) -> None: ...


class _PassthroughDictModel(BaseModel):
    """Pydantic model that lets any argument dictionary through for dynamic MCP tools."""

    model_config = ConfigDict(extra="allow")


class McpToolBridge:
    """Adapter that turns the tools of any MCP server into native `slapcrt.toolkit` tools."""

    def __init__(self, server_name: str, client: McpClientLike) -> None:
        self.server_name = server_name
        self._client = client

    async def load_tools(self) -> list[Tool[Any]]:
        response = await self._client.list_tools()
        raw_tools: list[dict[str, Any]] = list(response.get("tools") or [])
        wrapped: list[Tool[Any]] = []

        for mcp_tool in raw_tools:
            orig_name = str(mcp_tool.get("name", ""))
            namespaced = f"mcp__{self.server_name}__{orig_name}"
            desc = str(
                mcp_tool.get("description") or f"MCP tool {orig_name} from {self.server_name}"
            )
            schema: dict[str, Any] = dict(
                mcp_tool.get("inputSchema") or {"type": "object", "properties": {}}
            )

            def _make_exec(tool_name: str):
                async def _exec(
                    inp: _PassthroughDictModel, _ctx: ToolContext
                ) -> ToolExecutionOutput:
                    args = inp.model_dump()
                    call_res = await self._client.call_tool(tool_name, args)
                    content_items = call_res.get("content") or []
                    texts: list[str] = []
                    for item in content_items:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            texts.append(item["text"])
                        else:
                            texts.append(json.dumps(item))
                    return ToolExecutionOutput(
                        output="\n".join(texts) if texts else "(empty MCP response)",
                        is_error=bool(call_res.get("isError", False)),
                    )

                return _exec

            wrapped.append(
                Tool(
                    name=namespaced,
                    description=desc,
                    schema=_PassthroughDictModel,
                    input_json_schema=schema,
                    is_concurrency_safe=lambda _inp: False,
                    execute=_make_exec(orig_name),
                    deferred=True,
                    category=f"mcp:{self.server_name}",
                )
            )

        return wrapped

    async def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            await close_fn()
