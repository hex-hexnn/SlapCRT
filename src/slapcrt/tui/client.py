"""
Module `slapcrt.tui.client` — the reactive `HarnessClient` bridge between the `slapcrt.core` engine and the TUI.

This keeps the `slapcrt.core` engine completely independent of the Textual presentation layer.
`HarnessClient` subscribes to `SessionEvent` events from the `EventLog`, holds the current UI snapshot
(`HarnessUiSnapshot`, including the live-streamed text `streaming_text` and the latest diff)
and exposes an asynchronous `Future` for the `[Y/N]` decision cards (`request_permission`).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..core.budget import BudgetLimits
from ..core.context import ContextBreakdown, ContextManager
from ..core.escalation import EscalationEngine
from ..core.events import SessionEvent, SessionState
from ..core.loop import AgentRunOutcome
from ..core.router import ModelRouter
from ..core.session import SessionController, SessionUsageTotals
from ..core.validation import ValidationGate
from ..toolkit.executor import ToolExecutor
from ..toolkit.policy import ApprovalMode, PolicyEngine
from ..toolkit.sandbox import SandboxRunner
from .mascots import DEFAULT_MASCOT_ID, MASCOTS, MascotDefinition, get_mascot
from .skins import DEFAULT_THEME_ID, SLAP_THEMES, SlapTheme, get_theme


@dataclass(slots=True)
class UiFeedEntry:
    id: str
    kind: Literal[
        "user", "assistant", "tool", "validation", "escalation", "circuit_breaker", "system"
    ]
    title: str
    body: str
    is_error: bool = False
    code: str | None = None
    code_lang: str | None = None
    diff_before: str | None = None
    diff_after: str | None = None


@dataclass(slots=True)
class DiffEntry:
    id: str
    file_path: str
    before: str
    after: str


@dataclass(slots=True)
class PendingPermissionCard:
    request_id: str
    tool_name: str
    summary: str


@dataclass(slots=True)
class SlapBannerInfo:
    level: int
    to_model: str
    trigger: str
    timestamp: int


@dataclass(slots=True)
class ConnectProviderInput:
    kind: Literal["anthropic", "openai", "openai-compatible"]
    provider_id: str
    base_url: str | None = None
    api_key: str | None = None
    cheap_model: str | None = None
    frontier_model: str | None = None


@dataclass(slots=True)
class ConnectProviderResult:
    ok: bool
    summary: str


@dataclass(slots=True)
class HarnessUiSnapshot:
    session_id: str
    state: SessionState
    current_model: str
    escalation_level: int
    usage: SessionUsageTotals
    budget_max_usd: float | None
    theme: SlapTheme
    mascot: MascotDefinition
    feed: list[UiFeedEntry]
    streaming_text: str
    latest_diff: DiffEntry | None
    pending_permission: PendingPermissionCard | None
    last_slap_banner: SlapBannerInfo | None
    is_busy: bool
    approval_mode: ApprovalMode = "auto"


class HarnessClient:
    """Intermediary connecting `SessionController` + `AgentLoop` to the terminal view."""

    def __init__(
        self,
        session: SessionController,
        escalation: EscalationEngine,
        router: ModelRouter,
        validation_gate: ValidationGate,
        budget_limits: BudgetLimits,
        run_task: Callable[[str, Callable[[str], None]], Awaitable[AgentRunOutcome]],
        on_connect_provider: (
            Callable[[ConnectProviderInput], Awaitable[ConnectProviderResult]] | None
        ) = None,
        policy: PolicyEngine | None = None,
        context_manager: ContextManager | None = None,
        tool_executor: ToolExecutor | None = None,
        system_prompt: str | None = None,
        initial_theme_id: str | None = None,
        initial_mascot_id: str | None = None,
    ) -> None:
        self._session = session
        self._escalation = escalation
        self._router = router
        self._validation_gate = validation_gate
        self._budget_limits = budget_limits
        self._run_task = run_task
        self._on_connect_provider = on_connect_provider
        self._policy = policy
        self._context_manager = context_manager or ContextManager()
        self._tool_executor = tool_executor
        self._system_prompt = system_prompt

        self._theme = get_theme(initial_theme_id or DEFAULT_THEME_ID)
        self._mascot = get_mascot(initial_mascot_id or DEFAULT_MASCOT_ID)
        self._feed: list[UiFeedEntry] = []
        self._latest_diff: DiffEntry | None = None
        self._pending_permission: PendingPermissionCard | None = None
        self._permission_future: asyncio.Future[bool] | None = None
        self._last_slap_banner: SlapBannerInfo | None = None
        self._is_busy = False
        self._streaming_buffer = ""
        self._seq = 0
        self._listeners: list[Callable[[], None]] = []

        self._session.event_log.subscribe(self._on_session_event)

    def subscribe(self, listener: Callable[[], None]) -> Callable[[], None]:
        self._listeners.append(listener)

        def _unsub() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsub

    def get_snapshot(self) -> HarnessUiSnapshot:
        spec = self._router.current(self._session.escalation_level)
        u = self._session.usage
        return HarnessUiSnapshot(
            session_id=self._session.id,
            state=self._session.state,
            current_model=spec.model,
            escalation_level=self._session.escalation_level,
            usage=SessionUsageTotals(u.turns, u.tokens_in, u.tokens_out, u.cost_usd),
            budget_max_usd=self._budget_limits.max_cost_usd,
            theme=self._theme,
            mascot=self._mascot,
            feed=list(self._feed),
            streaming_text=self._streaming_buffer,
            latest_diff=self._latest_diff,
            pending_permission=self._pending_permission,
            last_slap_banner=self._last_slap_banner,
            is_busy=self._is_busy,
            approval_mode=self._policy.approval_mode if self._policy else "auto",
        )

    def set_approval_mode(self, mode: ApprovalMode) -> bool:
        if self._policy is None:
            return False
        self._policy.set_approval_mode(mode)
        self._notify()
        return True

    def get_context_breakdown(self) -> ContextBreakdown:
        tool_specs = self._tool_executor.get_tool_specs() if self._tool_executor else []
        unlocked = self._tool_executor.get_unlocked_tools() if self._tool_executor else []
        return self._context_manager.get_breakdown(
            messages=self._session.messages,
            system_prompt=self._system_prompt,
            tool_specs=tool_specs,
            unlocked_tools=unlocked,
        )

    async def compact_context_now(self) -> tuple[int, int]:
        compacted, before_tok, after_tok = await self._context_manager.compact_async(
            self._session.messages
        )
        if compacted is not self._session.messages:
            self._session.messages = list(compacted)
            self._session.emit(
                {
                    "type": "context_compacted",
                    "turn": self._session.usage.turns,
                    "tokensBefore": before_tok,
                    "tokensAfter": after_tok,
                    "savedTokens": max(0, before_tok - after_tok),
                }
            )
        return before_tok, after_tok

    def add_system_message(self, title: str, body: str, is_error: bool = False) -> None:
        self._push_entry("system", title, body, is_error)

    async def request_permission(
        self, tool_name: str, tool_input: dict[str, Any], reason: str | None = None
    ) -> bool:
        """Pauses tool execution on a `[Y/N]` decision card until the user responds."""
        self._seq += 1
        req_id = f"perm_{self._seq}"
        summary = f"{reason or 'Approval required'} — {json.dumps(tool_input)[:140]}"

        if self._session.state == "RUNNING":
            self._session.transition("BLOCKED")

        self._session.emit(
            {
                "type": "permission_requested",
                "turn": self._session.usage.turns,
                "requestId": req_id,
                "tool": tool_name,
                "summary": summary,
            }
        )

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._permission_future = fut
        self._pending_permission = PendingPermissionCard(
            request_id=req_id, tool_name=tool_name, summary=summary
        )
        self._notify()
        return await fut

    def resolve_permission(self, approved: bool, allow_always: bool = False) -> None:
        if self._pending_permission is None or self._permission_future is None:
            return
        req_id = self._pending_permission.request_id
        tool_name = self._pending_permission.tool_name
        fut = self._permission_future
        self._pending_permission = None
        self._permission_future = None

        if approved and allow_always and self._policy is not None:
            self._policy.allow_tool_for_session(tool_name)

        self._session.emit(
            {
                "type": "permission_resolved",
                "turn": self._session.usage.turns,
                "requestId": req_id,
                "approved": approved,
                "allowAlways": allow_always,
            }
        )

        if approved and self._session.state == "BLOCKED":
            self._session.transition("RUNNING")

        self._notify()
        if not fut.done():
            fut.set_result(approved)

    def trigger_manual_slap(self, target_level: int | None = None) -> None:
        if target_level == 0:
            from_model, to_model = self.reset_escalation()
            self.add_system_message(
                "Model Reset → L0",
                f"Switched back to base model: {from_model} → {to_model} (Slap L0).",
            )
            return

        level, from_model, to_model = self._escalation.manual_slap(target_level)
        self._session.set_escalation_level(level)
        self._session.emit(
            {
                "type": "escalation",
                "turn": self._session.usage.turns,
                "level": level,
                "from": from_model,
                "to": to_model,
                "trigger": "manual /slap command",
            }
        )

    def reset_escalation(self) -> tuple[str, str]:
        """Immediately drops the escalation ladder back to L0 (cheap/base model) and hides the slap banner."""
        _, from_model, to_model = self._escalation.reset_to_cheap()
        self._session.set_escalation_level(0)
        self._last_slap_banner = None
        self._notify()
        return from_model, to_model

    async def run_shell_command(self, command: str | None = None) -> None:
        """Runs a command or the most recently created/edited file straight from the prompt (no LLM tokens used)."""
        raw_cmd = (command or "").strip()
        if not raw_cmd:
            if self._latest_diff is None:
                self.add_system_message(
                    "Nothing to run",
                    "Provide a command (e.g. `!python app.py` or `/run pytest`) or let the agent create a file first.",
                    is_error=True,
                )
                return
            raw_cmd = _build_run_command_for_file(self._latest_diff.file_path)

        exec_cmd = _normalize_user_shell_command(raw_cmd)
        self._push_entry("user", "RUN", raw_cmd)

        runner = SandboxRunner()
        started = time.monotonic()
        res = await runner.run_shell(
            exec_cmd, cwd=self._session.cwd, timeout_sec=60.0, signal=self._session.signal
        )
        duration_ms = int((time.monotonic() - started) * 1000)
        sections: list[str] = [f"exit_code: {res.exit_code}"]
        if res.stdout.strip():
            sections.append(res.stdout.rstrip())
        if res.stderr.strip():
            sections.append(f"stderr:\n{res.stderr.rstrip()}")
        if res.timed_out:
            sections.append("(command timed out after 60s)")

        self._push_entry(
            "tool",
            f"RUN OUTPUT ({duration_ms}ms)",
            "\n".join(sections)[:4000],
            is_error=(res.exit_code != 0),
        )

    async def trigger_halt(self, details: str = "Triggered manually by user") -> None:
        if self._pending_permission is not None:
            self.resolve_permission(False)
        await self._session.halt("user_abort", details)
        self._notify()

    def set_theme(self, theme_id: str) -> bool:
        if theme_id not in SLAP_THEMES:
            return False
        self._theme = get_theme(theme_id)
        self._notify()
        return True

    def set_mascot(self, mascot_id: str) -> bool:
        if mascot_id not in MASCOTS:
            return False
        self._mascot = get_mascot(mascot_id)
        self._notify()
        return True

    async def connect_provider(self, inp: ConnectProviderInput) -> ConnectProviderResult:
        if self._on_connect_provider is None:
            return ConnectProviderResult(
                ok=False,
                summary="Provider hot-connect is unavailable. Run `slapcrt auth` from your terminal.",
            )
        res = await self._on_connect_provider(inp)
        self._notify()
        return res

    def get_escalation_engine(self) -> EscalationEngine:
        return self._escalation

    def get_validation_gate(self) -> ValidationGate:
        return self._validation_gate

    def get_budget_limits(self) -> BudgetLimits:
        return self._budget_limits

    async def run_prompt(self, prompt: str) -> AgentRunOutcome | None:
        if self._is_busy or self._session.is_terminal:
            msg = (
                f"Session is already in terminal state ({self._session.state})."
                if self._session.is_terminal
                else "Agent is currently busy."
            )
            self.add_system_message("Session unavailable", msg, is_error=True)
            return None

        self._is_busy = True
        self._streaming_buffer = ""
        self._notify()

        def _on_delta(chunk: str) -> None:
            self._streaming_buffer += chunk
            self._notify()

        try:
            return await self._run_task(prompt, _on_delta)
        finally:
            self._is_busy = False
            self._streaming_buffer = ""
            self._notify()

    def _on_session_event(self, evt: SessionEvent) -> None:
        etype = evt.get("type")
        if etype == "user_message":
            self._push_entry("user", "YOU", str(evt.get("text", "")))
        elif etype == "model_stream":
            self._streaming_buffer = ""
            txt = str(evt.get("text", ""))
            if txt.strip():
                cost = float(evt.get("costUsd", 0.0))
                self._push_entry("assistant", f"{evt.get('model')} (${cost:.5f})", txt)
            else:
                self._notify()
        elif etype == "tool_use":
            tool = str(evt.get("tool", ""))
            inp = evt.get("input") or {}
            if tool in ("edit_file", "write_file") and isinstance(inp.get("path"), str):
                self._seq += 1
                before = inp.get("oldText") if isinstance(inp.get("oldText"), str) else ""
                after = (
                    inp["newText"]
                    if isinstance(inp.get("newText"), str)
                    else inp["content"][:400]
                    if isinstance(inp.get("content"), str)
                    else ""
                )
                self._latest_diff = DiffEntry(
                    id=f"diff_{self._seq}",
                    file_path=inp["path"],
                    before=before,
                    after=after,
                )

            if tool == "write_file" and isinstance(inp.get("path"), str) and isinstance(inp.get("content"), str):
                path_str = inp["path"]
                lines = inp["content"].splitlines()
                preview_limit = 35
                code_preview = "\n".join(lines[:preview_limit])
                extra_note = (
                    f"... (+{len(lines) - preview_limit} more lines)"
                    if len(lines) > preview_limit
                    else ""
                )
                self._push_entry(
                    "tool",
                    f"TOOL → write_file ({path_str}, {len(lines)} lines)",
                    extra_note,
                    code=code_preview,
                    code_lang=_guess_lexer_for_path(path_str),
                )
            elif tool == "edit_file" and isinstance(inp.get("path"), str):
                path_str = inp["path"]
                old_txt = str(inp.get("oldText", ""))
                new_txt = str(inp.get("newText", ""))
                self._push_entry(
                    "tool",
                    f"TOOL → edit_file ({path_str})",
                    "",
                    diff_before=old_txt,
                    diff_after=new_txt,
                )
            elif tool == "bash" and isinstance(inp.get("command"), str):
                self._push_entry(
                    "tool",
                    "TOOL → bash",
                    "",
                    code=inp["command"],
                    code_lang="powershell" if sys.platform == "win32" else "bash",
                )
            elif tool == "read_file" and isinstance(inp.get("path"), str):
                start_l = inp.get("startLine")
                end_l = inp.get("endLine")
                span = f" (lines {start_l}–{end_l})" if start_l or end_l else ""
                self._push_entry("tool", "TOOL → read_file", f"{inp['path']}{span}")
            elif tool == "grep" and isinstance(inp.get("pattern"), str):
                target = f" in {inp['path']}" if inp.get("path") else ""
                self._push_entry("tool", "TOOL → grep", f'pattern: "{inp["pattern"]}"{target}')
            else:
                self._push_entry("tool", f"TOOL → {tool}", json.dumps(inp, ensure_ascii=False))
        elif etype == "tool_result":
            self._push_entry(
                "tool",
                f"RESULT ← {evt.get('tool')} ({evt.get('durationMs', 0)}ms)",
                str(evt.get("output", ""))[:500],
                is_error=bool(evt.get("isError", False)),
            )
        elif etype == "validation":
            gate = str(evt.get("gate", "")).upper()
            verdict = str(evt.get("verdict", "")).upper()
            self._push_entry(
                "validation",
                f"GATE [{gate}] → {verdict}",
                str(evt.get("details") or "Deterministic check succeeded."),
                is_error=(evt.get("verdict") == "fail"),
            )
        elif etype == "escalation":
            lvl = int(evt.get("level", 1))
            to_m = str(evt.get("to", ""))
            from_m = str(evt.get("from", ""))
            trig = str(evt.get("trigger", ""))
            self._last_slap_banner = SlapBannerInfo(
                level=lvl,
                to_model=to_m,
                trigger=trig,
                timestamp=int(evt.get("t", 0)),
            )
            self._push_entry(
                "escalation",
                f"{self._theme.slap_verb} → LEVEL {lvl} ({from_m} → {to_m})",
                trig,
            )
        elif etype == "context_compacted":
            before_t = int(evt.get("tokensBefore", 0) or 0)
            after_t = int(evt.get("tokensAfter", 0) or 0)
            saved_t = int(evt.get("savedTokens", 0) or 0)
            self._push_entry(
                "system",
                "CONTEXT COMPACTED",
                f"History compacted: {before_t:,} -> {after_t:,} est. tokens (saved {saved_t:,}).",
            )
        elif etype == "plan_update":
            raw_steps = evt.get("steps") or []
            done_n = sum(1 for s in raw_steps if s.get("status") in ("done", "skipped"))
            lines = [
                f"  [{str(s.get('status', 'pending')).upper():11s}] {s.get('title', '')}"
                for s in raw_steps
            ]
            self._push_entry(
                "system",
                f"PLAN ({done_n}/{len(raw_steps)} done)",
                "\n".join(lines) or "(empty plan)",
            )
        elif etype == "circuit_breaker":
            sha = evt.get("checkpointSha")
            lines = [str(evt.get("details") or "Execution halted immediately.")]
            if sha:
                lines.append(f"Checkpoint git SHA: {sha}")
            self._push_entry(
                "circuit_breaker",
                f"CIRCUIT BREAKER TRIPPED ({evt.get('reason')})",
                "\n".join(lines),
                is_error=True,
            )
        else:
            self._notify()

    def _push_entry(
        self,
        kind: Literal[
            "user", "assistant", "tool", "validation", "escalation", "circuit_breaker", "system"
        ],
        title: str,
        body: str,
        is_error: bool = False,
        code: str | None = None,
        code_lang: str | None = None,
        diff_before: str | None = None,
        diff_after: str | None = None,
    ) -> None:
        self._seq += 1
        self._feed.append(
            UiFeedEntry(
                id=f"msg_{self._seq}",
                kind=kind,
                title=title,
                body=body,
                is_error=is_error,
                code=code,
                code_lang=code_lang,
                diff_before=diff_before,
                diff_after=diff_after,
            )
        )
        self._notify()

    def _notify(self) -> None:
        for listener in list(self._listeners):
            listener()


def _python_shell_cmd() -> str:
    return f'& "{sys.executable}"' if sys.platform == "win32" else f'"{sys.executable}"'


def _normalize_user_shell_command(command: str) -> str:
    """Replaces a leading `python ` / `python3 ` with the active `sys.executable` interpreter (reliable on Windows)."""
    lowered = command.lower()
    if lowered.startswith("python3 "):
        return f"{_python_shell_cmd()} {command[8:]}"
    if lowered.startswith("python "):
        return f"{_python_shell_cmd()} {command[7:]}"
    return command


def _build_run_command_for_file(file_path: str) -> str:
    """Picks the default run command for the most recently written file."""
    suffix = Path(file_path).suffix.lower()
    quoted = f'"{file_path}"'
    if suffix == ".py":
        return f"python {quoted}"
    if suffix in (".js", ".mjs", ".cjs"):
        return f"node {quoted}"
    if suffix == ".ts":
        return f"npx tsx {quoted}"
    if suffix == ".ps1":
        return f"powershell -ExecutionPolicy Bypass -File {quoted}"
    if suffix == ".sh":
        return f"sh {quoted}"
    return f"& {quoted}" if sys.platform == "win32" else f"./{file_path}"


def _guess_lexer_for_path(file_path: str) -> str:
    """Maps a file extension to the matching Pygments/Rich Syntax lexer name."""
    mapping = {
        ".py": "python",
        ".js": "javascript",
        ".mjs": "javascript",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".jsx": "jsx",
        ".json": "json",
        ".toml": "toml",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".md": "markdown",
        ".html": "html",
        ".css": "css",
        ".sql": "sql",
        ".sh": "bash",
        ".ps1": "powershell",
        ".rs": "rust",
        ".go": "go",
        ".c": "c",
        ".cpp": "cpp",
        ".java": "java",
    }
    return mapping.get(Path(file_path).suffix.lower(), "text")
