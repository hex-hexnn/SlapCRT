from __future__ import annotations

from typing import Any

from .background import BackgroundProcessManager, ManagedProcess
from .executor import (
    HaltTriggerInfo,
    PermissionPrompter,
    ToolCallRequest,
    ToolCallResult,
    ToolExecutor,
    create_search_tools_tool,
)
from .hooks import DeterministicHooksConfig, ShellHooksRunner
from .mcp_bridge import McpClientLike, McpToolBridge
from .policy import ApprovalMode, PolicyDecisionKind, PolicyEngine, PolicyEvaluation, PolicyRule
from .sandbox import (
    RunCommandResult,
    SandboxRunner,
    SandboxViolationError,
    is_path_inside_cwd,
    is_sensitive_path,
    resolve_sandboxed_path,
)
from .skills import SkillLoader, SkillMetadata, create_load_skill_tool
from .tool import Tool, ToolContext, ToolExecutionOutput, pydantic_to_json_schema
from .tools import (
    create_background_tools,
    create_bash_tool,
    create_edit_file_tool,
    create_git_tool,
    create_grep_tool,
    create_read_file_tool,
    create_test_runner_tool,
    create_write_file_tool,
)


def create_builtin_tools(test_command: str = "pytest") -> list[Tool[Any]]:
    """Returns the full set of 7 built-in coding tools."""
    runner = SandboxRunner()
    return [
        create_read_file_tool(),
        create_write_file_tool(),
        create_edit_file_tool(),
        create_grep_tool(),
        create_bash_tool(runner),
        create_git_tool(runner),
        create_test_runner_tool(test_command, runner),
    ]


__all__ = [
    "ApprovalMode",
    "BackgroundProcessManager",
    "DeterministicHooksConfig",
    "HaltTriggerInfo",
    "ManagedProcess",
    "McpClientLike",
    "McpToolBridge",
    "PermissionPrompter",
    "PolicyDecisionKind",
    "PolicyEngine",
    "PolicyEvaluation",
    "PolicyRule",
    "RunCommandResult",
    "SandboxRunner",
    "SandboxViolationError",
    "ShellHooksRunner",
    "SkillLoader",
    "SkillMetadata",
    "Tool",
    "ToolCallRequest",
    "ToolCallResult",
    "ToolContext",
    "ToolExecutionOutput",
    "ToolExecutor",
    "create_background_tools",
    "create_bash_tool",
    "create_builtin_tools",
    "create_edit_file_tool",
    "create_git_tool",
    "create_grep_tool",
    "create_load_skill_tool",
    "create_read_file_tool",
    "create_search_tools_tool",
    "create_test_runner_tool",
    "create_write_file_tool",
    "is_path_inside_cwd",
    "is_sensitive_path",
    "pydantic_to_json_schema",
    "resolve_sandboxed_path",
]
