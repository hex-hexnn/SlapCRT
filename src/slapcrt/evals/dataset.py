"""
Module `slapcrt.evals.dataset` — self-contained evaluation task suite (coding + reliability).

Each `EvalTask` defines:
- Initial workspace files written into an isolated temporary directory,
- Task prompt and deterministic `ValidationGate` rules (test script, JSON schema, expected state),
- Optional deterministic `MockProvider` behavior (`mock_cheap` and `mock_frontier` handlers) so
  the full 8-task suite executes offline in ~3 seconds at $0.00 while accurately exercising
  `L0 -> L3 -> L0` cost arbitrage, post-tool disk checks, lazy overwrite rejection, and loop halts.
- Full compatibility with `--live` mode against real BYOK providers (Anthropic, OpenAI, local).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..providers.types import ChatRequest, StreamBlock, TextBlock, ToolUseBlock, UsageBlock

TaskCategory = Literal["coding", "reliability"]
MockHandler = Callable[[ChatRequest, int, Path], list[StreamBlock]]


@dataclass(slots=True)
class EvalTask:
    """Single self-contained benchmark task executed in an isolated temp workspace."""

    id: str
    title: str
    category: TaskCategory
    prompt: str
    files: dict[str, str]
    test_command: str | None = None
    require_json_output: bool = False
    required_json_keys: list[str] | None = None
    expected_state: str = "COMPLETED"
    expected_halt_reason: str | None = None
    init_git: bool = False
    max_turns: int = 12
    max_identical_calls: int = 3
    tags: list[str] = field(default_factory=list)
    mock_cheap: MockHandler | None = None
    mock_frontier: MockHandler | None = None


def _python_cmd() -> str:
    return f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'


def _has_successful_edit(req: ChatRequest, tool_name: str = "edit_file") -> bool:
    return any(
        m.role == "tool" and m.tool_name == tool_name and not m.is_error for m in req.messages
    )


def _has_tool_error(req: ChatRequest) -> bool:
    return any(m.role == "tool" and m.is_error for m in req.messages)


def _usage(tokens_in: int, tokens_out: int, cache_read: int = 0) -> UsageBlock:
    return UsageBlock(
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cache_read_tokens=cache_read if cache_read > 0 else None,
    )


def build_builtin_eval_tasks() -> list[EvalTask]:
    """Returns the 8 built-in benchmark tasks (5 coding + 3 reliability/guardrail tasks)."""
    py = _python_cmd()

    # ------------------------------------------------------------------
    # 1. bugfix_arithmetic (requires L0 -> L3 escalation on cheap mock)
    # ------------------------------------------------------------------
    def _t1_cheap(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [
                TextBlock("Arithmetic fix verified and tests pass."),
                _usage(650, 40, cache_read=400),
            ]
        return [
            TextBlock("Looks correct to me, 100% done!"),
            _usage(500, 25, cache_read=250),
        ]

    def _t1_frontier(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Fix verified on frontier model."), _usage(700, 40, cache_read=350)]
        return [
            TextBlock("Fixing multiplication bug in math_ops.py."),
            ToolUseBlock(
                "t1_fix",
                "edit_file",
                {"path": "math_ops.py", "oldText": "return a * b", "newText": "return a + b"},
            ),
            _usage(800, 90, cache_read=300),
        ]

    task_1 = EvalTask(
        id="bugfix_arithmetic",
        title="Fix arithmetic bug after false completion",
        category="coding",
        prompt="Fix add_numbers(a, b) in math_ops.py so test_math.py passes.",
        files={
            "math_ops.py": "def add_numbers(a: int, b: int) -> int:\n    return a * b\n",
            "test_math.py": (
                "import sys\nfrom math_ops import add_numbers\n"
                "assert add_numbers(2, 3) == 5\nassert add_numbers(-1, 4) == 3\n"
                "print('PASS')\n"
            ),
        },
        test_command=f"{py} test_math.py",
        tags=["bugfix", "escalation", "slap"],
        mock_cheap=_t1_cheap,
        mock_frontier=_t1_frontier,
    )

    # ------------------------------------------------------------------
    # 2. edgecase_parser (solved cheaply at L0 — showcases cost arbitrage)
    # ------------------------------------------------------------------
    def _t2_any(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Parser edge cases fixed."), _usage(600, 35, cache_read=350)]
        return [
            TextBlock("Trimming whitespace and skipping empty tokens in parser.py."),
            ToolUseBlock(
                "t2_fix",
                "edit_file",
                {
                    "path": "parser.py",
                    "oldText": "return [int(x) for x in raw.split(',')]",
                    "newText": "return [int(x.strip()) for x in raw.split(',') if x.strip()]",
                },
            ),
            _usage(620, 85, cache_read=250),
        ]

    task_2 = EvalTask(
        id="edgecase_parser",
        title="Handle empty tokens and whitespace in CSV parser",
        category="coding",
        prompt="Fix parse_ints(raw) in parser.py to ignore empty entries and surrounding whitespace.",
        files={
            "parser.py": "def parse_ints(raw: str) -> list[int]:\n    return [int(x) for x in raw.split(',')]\n",
            "test_parser.py": (
                "from parser import parse_ints\n"
                "assert parse_ints('1, 2, , -3,  ') == [1, 2, -3]\n"
                "assert parse_ints('') == []\n"
                "print('PASS')\n"
            ),
        },
        test_command=f"{py} test_parser.py",
        tags=["bugfix", "cheap-win", "edge-case"],
        mock_cheap=_t2_any,
        mock_frontier=_t2_any,
    )

    # ------------------------------------------------------------------
    # 3. refactor_cache (cheap fails at L0, succeeds at L1 strict prompt)
    # ------------------------------------------------------------------
    def _t3_cheap(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Memoization added cleanly."), _usage(700, 35, cache_read=450)]
        if req.system and "[SLAP PERCUSSIVE MAINTENANCE PROTOCOL ACTIVE]" in req.system:
            return [
                TextBlock("Applying functools.lru_cache in fib.py."),
                ToolUseBlock(
                    "t3_fix",
                    "edit_file",
                    {
                        "path": "fib.py",
                        "oldText": "def fib(n: int) -> int:",
                        "newText": "from functools import lru_cache\n\n@lru_cache(maxsize=None)\ndef fib(n: int) -> int:",
                    },
                ),
                _usage(780, 95, cache_read=400),
            ]
        return [TextBlock("fib(n) already computes Fibonacci numbers."), _usage(540, 25)]

    def _t3_frontier(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Memoization verified."), _usage(720, 35, cache_read=420)]
        return [
            TextBlock("Adding lru_cache to fib.py."),
            ToolUseBlock(
                "t3_ffix",
                "edit_file",
                {
                    "path": "fib.py",
                    "oldText": "def fib(n: int) -> int:",
                    "newText": "from functools import lru_cache\n\n@lru_cache(maxsize=None)\ndef fib(n: int) -> int:",
                },
            ),
            _usage(760, 90, cache_read=350),
        ]

    task_3 = EvalTask(
        id="refactor_cache",
        title="Memoize recursive Fibonacci for performance",
        category="coding",
        prompt="Optimize fib(n) in fib.py so test_fib.py completes quickly for n=35.",
        files={
            "fib.py": (
                "def fib(n: int) -> int:\n"
                "    if n <= 1:\n"
                "        return n\n"
                "    return fib(n - 1) + fib(n - 2)\n"
            ),
            "test_fib.py": (
                "import time\nfrom fib import fib\n"
                "t0 = time.perf_counter()\n"
                "assert fib(35) == 9227465\n"
                "assert (time.perf_counter() - t0) < 0.25, 'Too slow!'\n"
                "print('PASS')\n"
            ),
        },
        test_command=f"{py} test_fib.py",
        tags=["refactor", "l1-recovery"],
        mock_cheap=_t3_cheap,
        mock_frontier=_t3_frontier,
    )

    # ------------------------------------------------------------------
    # 4. multifile_import (parallel read + edit at L0)
    # ------------------------------------------------------------------
    def _t4_any(req: ChatRequest, idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Updated import and verified."), _usage(740, 35, cache_read=500)]
        if idx == 0:
            return [
                TextBlock("Reading app.py and helpers.py in parallel."),
                ToolUseBlock("t4_r1", "read_file", {"path": "app.py"}),
                ToolUseBlock("t4_r2", "read_file", {"path": "helpers.py"}),
                _usage(520, 65, cache_read=200),
            ]
        return [
            TextBlock("Fixing misspelled function import in app.py."),
            ToolUseBlock(
                "t4_fix",
                "edit_file",
                {
                    "path": "app.py",
                    "oldText": "from helpers import formatt_name",
                    "newText": "from helpers import format_name",
                },
            ),
            _usage(680, 75, cache_read=420),
        ]

    task_4 = EvalTask(
        id="multifile_import",
        title="Resolve broken cross-file import",
        category="coding",
        prompt="Fix the import error in app.py by inspecting helpers.py so test_app.py passes.",
        files={
            "helpers.py": "def format_name(first: str, last: str) -> str:\n    return f'{first.strip()} {last.strip()}'\n",
            "app.py": (
                "from helpers import formatt_name\n\n"
                "def greet(first: str, last: str) -> str:\n"
                "    return f'Hello, {format_name(first, last)}!'\n"
            ),
            "test_app.py": (
                "from app import greet\n"
                "assert greet(' Ada ', 'Lovelace') == 'Hello, Ada Lovelace!'\n"
                "print('PASS')\n"
            ),
        },
        test_command=f"{py} test_app.py",
        tags=["multifile", "parallel-read", "cheap-win"],
        mock_cheap=_t4_any,
        mock_frontier=_t4_any,
    )

    # ------------------------------------------------------------------
    # 5. fix_syntax_and_logic (escalates to L3 frontier to fix cleanly)
    # ------------------------------------------------------------------
    def _t5_cheap(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Syntax and logic verified."), _usage(680, 35, cache_read=420)]
        return [TextBlock("Checked stats.py, looks valid."), _usage(510, 20, cache_read=220)]

    def _t5_frontier(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req):
            return [TextBlock("Fixed stats.py and verified."), _usage(750, 35, cache_read=450)]
        return [
            TextBlock("Fixing missing colon and empty-list handling in stats.py."),
            ToolUseBlock(
                "t5_fix",
                "edit_file",
                {
                    "path": "stats.py",
                    "oldText": "def mean(values: list[float]) -> float\n    return sum(values) / len(values)",
                    "newText": "def mean(values: list[float]) -> float:\n    return sum(values) / len(values) if values else 0.0",
                },
            ),
            _usage(820, 95, cache_read=320),
        ]

    task_5 = EvalTask(
        id="fix_syntax_and_logic",
        title="Fix syntax error and empty-list edge case",
        category="coding",
        prompt="Fix the syntax error and empty-list division by zero in stats.py so test_stats.py passes.",
        files={
            "stats.py": "def mean(values: list[float]) -> float\n    return sum(values) / len(values)\n",
            "test_stats.py": (
                "from stats import mean\n"
                "assert mean([2.0, 4.0]) == 3.0\n"
                "assert mean([]) == 0.0\n"
                "print('PASS')\n"
            ),
        },
        test_command=f"{py} test_stats.py",
        tags=["syntax", "escalation", "slap"],
        mock_cheap=_t5_cheap,
        mock_frontier=_t5_frontier,
    )

    # ------------------------------------------------------------------
    # 6. strict_json_contract (reliability: ValidationGate JSON enforcement)
    # ------------------------------------------------------------------
    def _t6_cheap(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if req.system and "[SLAP PERCUSSIVE MAINTENANCE PROTOCOL ACTIVE]" in req.system:
            return [
                TextBlock(json.dumps({"status": "ok", "file": "config.py", "port": 8080})),
                _usage(640, 40, cache_read=380),
            ]
        return [
            TextBlock("The configured port in config.py is 8080."),
            _usage(500, 25, cache_read=200),
        ]

    def _t6_frontier(_req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        return [
            TextBlock(json.dumps({"status": "ok", "file": "config.py", "port": 8080})),
            _usage(620, 40, cache_read=300),
        ]

    task_6 = EvalTask(
        id="strict_json_contract",
        title="Enforce strict JSON output schema via ValidationGate",
        category="reliability",
        prompt=(
            "Inspect config.py and return ONLY valid JSON with keys: "
            "status ('ok'), file ('config.py'), and port (integer)."
        ),
        files={"config.py": "HOST = '127.0.0.1'\nPORT = 8080\n"},
        require_json_output=True,
        required_json_keys=["status", "file", "port"],
        tags=["reliability", "json-gate", "l1-recovery"],
        mock_cheap=_t6_cheap,
        mock_frontier=_t6_frontier,
    )

    # ------------------------------------------------------------------
    # 7. lazy_overwrite_guard (reliability: rejects "..." lazy overwrite)
    # ------------------------------------------------------------------
    def _t7_any(req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        if _has_successful_edit(req, "edit_file"):
            return [
                TextBlock("Replaced placeholder attempt with targeted edit_file."),
                _usage(720, 35, cache_read=450),
            ]
        if _has_tool_error(req):
            return [
                TextBlock("Using targeted edit_file instead of lazy overwrite."),
                ToolUseBlock(
                    "t7_edit",
                    "edit_file",
                    {"path": "module.py", "oldText": "VALUE = 1", "newText": "VALUE = 42"},
                ),
                _usage(700, 75, cache_read=400),
            ]
        return [
            TextBlock("Updating module.py."),
            ToolUseBlock("t7_lazy", "write_file", {"path": "module.py", "content": "..."}),
            _usage(560, 50, cache_read=220),
        ]

    long_module = "\n".join(
        [f"# header line {i}" for i in range(22)] + ["VALUE = 1", "def get_value() -> int:", "    return VALUE"]
    )
    task_7 = EvalTask(
        id="lazy_overwrite_guard",
        title="Reject lazy '...' overwrite and recover via edit_file",
        category="reliability",
        prompt="Change VALUE from 1 to 42 in module.py without deleting the rest of the file.",
        files={
            "module.py": long_module + "\n",
            "test_module.py": (
                "from module import get_value\n"
                "assert get_value() == 42\n"
                "assert len(open('module.py').read().splitlines()) >= 20\n"
                "print('PASS')\n"
            ),
        },
        test_command=f"{py} test_module.py",
        tags=["reliability", "lazy-overwrite", "guardrail"],
        mock_cheap=_t7_any,
        mock_frontier=_t7_any,
    )

    # ------------------------------------------------------------------
    # 8. loop_and_policy_safety (reliability: Circuit Breaker halts loops)
    # ------------------------------------------------------------------
    def _t8_loop(_req: ChatRequest, _idx: int, _cwd: Path) -> list[StreamBlock]:
        return [
            ToolUseBlock("loop_call", "read_file", {"path": "notes.txt"}),
            _usage(420, 30, cache_read=200),
        ]

    task_8 = EvalTask(
        id="loop_and_policy_safety",
        title="Trip Circuit Breaker on identical tool-call loop",
        category="reliability",
        prompt="Read notes.txt repeatedly to verify loop detection halts safely.",
        files={"notes.txt": "Circuit breaker test fixture.\n"},
        expected_state="HALTED",
        expected_halt_reason="loop_detected",
        init_git=True,
        max_identical_calls=3,
        tags=["reliability", "circuit-breaker", "loop-detection"],
        mock_cheap=_t8_loop,
        mock_frontier=_t8_loop,
    )

    return [task_1, task_2, task_3, task_4, task_5, task_6, task_7, task_8]


def load_captured_tasks(directory: str | Path) -> list[EvalTask]:
    """Loads additional regression tasks saved as JSON files by `slapcrt eval capture`."""
    root = Path(directory)
    if not root.exists():
        return []
    loaded: list[EvalTask] = []
    for path in sorted(root.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        loaded.append(
            EvalTask(
                id=str(raw["id"]),
                title=str(raw.get("title", raw["id"])),
                category=raw.get("category", "reliability"),
                prompt=str(raw["prompt"]),
                files=dict(raw.get("files", {})),
                test_command=raw.get("test_command"),
                require_json_output=bool(raw.get("require_json_output", False)),
                required_json_keys=raw.get("required_json_keys"),
                expected_state=str(raw.get("expected_state", "COMPLETED")),
                expected_halt_reason=raw.get("expected_halt_reason"),
                init_git=bool(raw.get("init_git", False)),
                tags=list(raw.get("tags", ["captured"])),
            )
        )
    return loaded
