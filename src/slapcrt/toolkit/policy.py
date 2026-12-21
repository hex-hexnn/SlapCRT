"""
Module `slapcrt.toolkit.policy` — the deterministic permission engine `PolicyEngine` (deny-first).

How does rule precedence work?
Regardless of rule order or specificity, a strict hierarchy applies:
    `critical_deny` (4) > `deny` (3) > `ask` (2) > `allow` (1)

- `critical_deny`: immediately trips the `Circuit Breaker` safety switch (`HALTED`) and saves a Git
  checkpoint (e.g. `rm -rf`, `rmdir /s /q`, `Remove-Item -Recurse`, `git push --force`, writes
  outside `cwd`).
- `deny`: refuses the tool call and returns an error to the model (and tools on the `denied_tools`
  list are additionally stripped BEFORE their schemas ever reach the LLM prompt!).
- `ask`: halts the session in the `BLOCKED` state and shows the user a `[Y/N]` decision card.
- `allow`: performs the operation and records it in the JSONL log.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from .sandbox import is_path_inside_cwd, is_sensitive_path

PolicyDecisionKind = Literal["allow", "ask", "deny", "critical_deny"]
ApprovalMode = Literal["guarded", "auto", "overdrive"]

GUARDED_ASK_TOOLS = {"write_file", "edit_file", "bash", "bg_start", "bg_stop"}
AUTO_ASK_TOOLS = {"bg_start"}

DECISION_PRECEDENCE: dict[PolicyDecisionKind, int] = {
    "critical_deny": 4,
    "deny": 3,
    "ask": 2,
    "allow": 1,
}


@dataclass(slots=True)
class PolicyEvaluation:
    """The policy engine's verdict for a specific tool call."""

    decision: PolicyDecisionKind
    reason: str | None = None


@dataclass(slots=True)
class PolicyRule:
    """A custom permission rule defined by the user."""

    id: str
    decision: PolicyDecisionKind
    reason: str
    tool: str | None = None
    command_pattern: re.Pattern[str] | None = None


# Default list of critically dangerous commands (POSIX as well as Windows CMD / PowerShell)
DEFAULT_CRITICAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f?|-[a-zA-Z]*f[a-zA-Z]*r|--recursive)\b", re.I),
        "Recursive file deletion (rm -r / rm -rf) is critically forbidden",
    ),
    (
        re.compile(r"\b(rmdir|rd)\b[^;|&\n]*/s\b", re.I),
        "Windows recursive directory removal (rmdir /s) is critically forbidden",
    ),
    (
        re.compile(r"\b(del|erase)\b[^;|&\n]*/([sq])\b", re.I),
        "Windows bulk file deletion (del /s or /q) is critically forbidden",
    ),
    (
        re.compile(r"\b(Remove-Item|ri)\b[^;|&\n]*-Recurse\b", re.I),
        "PowerShell recursive Remove-Item is critically forbidden",
    ),
    (
        re.compile(
            r"(^|[;&|]\s*)(sudo|su|doas|runas)\b|\bStart-Process\b[^;|&\n]*-Verb\s+RunAs\b", re.I
        ),
        "Privilege escalation (sudo/su/runas) is critically forbidden",
    ),
    (
        re.compile(r"\b(shutdown|reboot|halt|poweroff|Stop-Computer|Restart-Computer)\b", re.I),
        "System shutdown/reboot command is critically forbidden",
    ),
    (
        re.compile(r"\b(mkfs(\.[a-z0-9]+)?|dd\s+[^;|&\n]*of=|format\s+[a-zA-Z]:)\b", re.I),
        "Disk formatting or raw device write is critically forbidden",
    ),
    (
        re.compile(
            r"\bgit\s+(push\s+[^;|&\n]*(--force|-f)\b|reset\s+--hard\b|clean\s+-[a-zA-Z]*f)", re.I
        ),
        "Destructive git operation (push --force / reset --hard / clean -f) is critically forbidden",
    ),
    (
        re.compile(r"\b(chmod\s+-R\s+777|chown\s+-R)\b", re.I),
        "Recursive permission/ownership override is critically forbidden",
    ),
    (
        re.compile(r'(^|[\s"\'\\/])(\.ssh|\.aws|\.gnupg|credentials\.yaml)([\s"\'\\/]|$)', re.I),
        "Accessing or modifying sensitive credential paths is critically forbidden",
    ),
]

DEFAULT_ASK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(npm\s+(install|i)\s+-g|pnpm\s+add\s+-g|pip\s+install|winget\s+install|choco\s+install)\b",
            re.I,
        ),
        "Global or system package installation requires human approval",
    ),
    (
        re.compile(r"\bgit\s+(push|commit)\b", re.I),
        "Git commit/push requires human approval",
    ),
]

NETWORK_CMD_RE = re.compile(
    r"\b(curl|wget|Invoke-WebRequest|Invoke-RestMethod|iwr|irm)\b([^\n;|]*)", re.I
)
REDIRECT_RE = re.compile(r'(?:>|Out-File|Set-Content)\s+["\']?([^\s;"\'|]+)', re.I)
URL_HOST_RE = re.compile(r'https?://([^/\s"\']+)', re.I)


class PolicyEngine:
    """Deterministic permission-checking engine that lives outside the model's system prompt."""

    def __init__(
        self,
        denied_tools: list[str] | None = None,
        network_allowlist: list[str] | None = None,
        custom_rules: list[PolicyRule] | None = None,
        allow_dotenv_read: bool = False,
        approval_mode: ApprovalMode = "auto",
    ) -> None:
        self._denied_tools = set(denied_tools or [])
        self._network_allowlist = {h.lower() for h in (network_allowlist or [])}
        self._custom_rules = list(custom_rules or [])
        self._allow_dotenv_read = allow_dotenv_read
        self._approval_mode: ApprovalMode = approval_mode
        self._session_allowlist: set[str] = set()

    @property
    def approval_mode(self) -> ApprovalMode:
        return self._approval_mode

    def set_approval_mode(self, mode: ApprovalMode) -> None:
        self._approval_mode = mode

    def allow_tool_for_session(self, tool_name: str) -> None:
        """Grants session-wide approval for a tool (triggered by `[A]` on the decision card)."""
        self._session_allowlist.add(tool_name)

    def is_tool_allowed_in_prompt(self, tool_name: str) -> bool:
        """Pre-filtering: strips blocked tools before they reach the `tools` schema in the LLM request."""
        if tool_name in self._denied_tools:
            return False
        for rule in self._custom_rules:
            if (
                rule.tool == tool_name
                and rule.command_pattern is None
                and rule.decision in ("deny", "critical_deny")
            ):
                return False
        return True

    def evaluate(
        self, tool_name: str, tool_input: dict[str, Any], cwd: str
    ) -> PolicyEvaluation:
        """Assesses the safety of a tool call and returns the highest-priority decision."""
        candidates: list[PolicyEvaluation] = [PolicyEvaluation(decision="allow")]

        if tool_name in self._denied_tools:
            candidates.append(
                PolicyEvaluation(
                    decision="deny", reason=f'Tool "{tool_name}" is on the deny list'
                )
            )

        # 1. Check file-path arguments
        path_arg = (
            tool_input.get("path")
            if isinstance(tool_input.get("path"), str)
            else tool_input.get("subpath")
            if isinstance(tool_input.get("subpath"), str)
            else None
        )

        if path_arg:
            if not is_path_inside_cwd(cwd, path_arg):
                is_write = tool_name in ("write_file", "edit_file")
                candidates.append(
                    PolicyEvaluation(
                        decision="critical_deny" if is_write else "ask",
                        reason=(
                            f'Write outside workspace cwd ("{path_arg}") is critically forbidden'
                            if is_write
                            else f'Reading outside workspace cwd ("{path_arg}") requires approval'
                        ),
                    )
                )

            if is_sensitive_path(path_arg):
                is_dotenv = bool(re.search(r"(^|[\\/])\.env(\.|$)", path_arg, re.I))
                if not (is_dotenv and tool_name == "read_file" and self._allow_dotenv_read):
                    candidates.append(
                        PolicyEvaluation(
                            decision="critical_deny",
                            reason=f'Access to sensitive file "{path_arg}" is critically forbidden',
                        )
                    )

        # 2. Check the shell command (`bash`, `test_runner`)
        cmd = tool_input.get("command") if isinstance(tool_input.get("command"), str) else None
        if cmd:
            for pattern, reason in DEFAULT_CRITICAL_PATTERNS:
                if pattern.search(cmd):
                    candidates.append(PolicyEvaluation(decision="critical_deny", reason=reason))

            # Check write redirections (`> /etc/passwd`, `Out-File ../file`)
            redir = REDIRECT_RE.search(cmd)
            if redir and redir.group(1):
                target = redir.group(1)
                if not is_path_inside_cwd(cwd, target) or is_sensitive_path(target):
                    candidates.append(
                        PolicyEvaluation(
                            decision="critical_deny",
                            reason=f'Shell write redirection outside cwd or to sensitive target ("{target}") is critically forbidden',
                        )
                    )

            for pattern, reason in DEFAULT_ASK_PATTERNS:
                if pattern.search(cmd):
                    candidates.append(PolicyEvaluation(decision="ask", reason=reason))

            net_match = NETWORK_CMD_RE.search(cmd)
            if net_match:
                args_seg = net_match.group(2) or ""
                url_match = URL_HOST_RE.search(args_seg)
                host = url_match.group(1).lower() if url_match else None
                if not host or host not in self._network_allowlist:
                    host_info = f" to {host}" if host else ""
                    candidates.append(
                        PolicyEvaluation(
                            decision="ask",
                            reason=f"Network access via {net_match.group(1)}{host_info} requires human approval",
                        )
                    )

        # 3. Check the `git` tool and approval-mode requirements
        if tool_name == "git" and tool_input.get("action") in ("commit", "add"):
            if tool_input.get("action") == "commit" or self._approval_mode == "guarded":
                candidates.append(
                    PolicyEvaluation(
                        decision="ask",
                        reason=f"Git {tool_input.get('action')} requires human approval",
                    )
                )

        if self._approval_mode == "guarded" and tool_name in GUARDED_ASK_TOOLS:
            candidates.append(
                PolicyEvaluation(
                    decision="ask",
                    reason=f'Guarded mode requires approval before running "{tool_name}"',
                )
            )
        elif self._approval_mode == "auto" and tool_name in AUTO_ASK_TOOLS:
            candidates.append(
                PolicyEvaluation(
                    decision="ask",
                    reason=f'Auto mode requires approval before starting background process ("{tool_name}")',
                )
            )

        # 4. User-defined rules
        for rule in self._custom_rules:
            if rule.tool and rule.tool != tool_name:
                continue
            if rule.command_pattern and (not cmd or not rule.command_pattern.search(cmd)):
                continue
            candidates.append(PolicyEvaluation(decision=rule.decision, reason=rule.reason))

        # Pick the highest priority (critical_deny > deny > ask > allow)
        winner = PolicyEvaluation(decision="allow")
        for cand in candidates:
            if DECISION_PRECEDENCE[cand.decision] > DECISION_PRECEDENCE[winner.decision]:
                winner = cand

        # In `overdrive` mode (or when the user pressed [A] Always for this tool), downgrade `ask` -> `allow`
        # while NEVER downgrading `critical_deny` or `deny`!
        if winner.decision == "ask" and (
            self._approval_mode == "overdrive" or tool_name in self._session_allowlist
        ):
            return PolicyEvaluation(decision="allow")

        return winner
