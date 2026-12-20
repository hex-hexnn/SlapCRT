"""
Module `slapcrt.toolkit.sandbox` — isolation of disk paths and system subprocesses.

Design principle: "Never rely on the system prompt to enforce security boundaries".
This module enforces two hard barriers in plain Python code:
1. No file tool may escape the project directory `cwd` (protection against `../../`) or touch
   sensitive secrets (`.ssh`, `.aws`, `.gnupg`, `.env`, `credentials.yaml`).
2. Every shell command runs with a hard timeout, a cap on stdout/stderr size, and immediate
   termination of the subprocess (`process.kill()`) when the `Circuit Breaker` emergency switch
   (`AbortSignal`) fires.
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from ..providers.types import AbortSignal

SENSITIVE_BASENAMES = {"credentials.yaml", "id_rsa", "id_ed25519"}
SENSITIVE_SEGMENTS = {".ssh", ".aws", ".gnupg"}


class SandboxViolationError(Exception):
    """Exception raised on an attempt to escape the working directory or access secrets (triggers HALTED)."""

    def __init__(self, message: str, critical: bool = True) -> None:
        super().__init__(message)
        self.critical = critical


def is_sensitive_path(target_path: str | Path) -> bool:
    """Checks whether the path points to SSH keys, cloud credentials, or `.env` files."""
    normalized = str(target_path).replace("\\", "/").lower()
    segments = [seg for seg in normalized.split("/") if seg]
    for seg in segments:
        if seg in SENSITIVE_SEGMENTS:
            return True
    base = segments[-1] if segments else ""
    if base in SENSITIVE_BASENAMES:
        return True
    if base == ".env" or base.startswith(".env."):
        return True
    return False


def is_path_inside_cwd(cwd: str | Path, candidate_path: str | Path) -> bool:
    """
    Verifies (accounting for letter case and drive letters on Windows)
    that `candidate_path`, after resolving `..`, really lies inside `cwd`.
    """
    resolved_cwd = Path(cwd).resolve()
    resolved_target = (resolved_cwd / candidate_path).resolve()

    if os.name == "nt":
        cwd_norm = str(resolved_cwd).lower()
        target_norm = str(resolved_target).lower()
        if cwd_norm == target_norm:
            return True
        return target_norm.startswith(cwd_norm.rstrip("\\") + "\\")

    return resolved_target == resolved_cwd or resolved_cwd in resolved_target.parents


def resolve_sandboxed_path(
    cwd: str | Path,
    target_path: str | Path,
    allow_outside_cwd: bool = False,
    allow_dotenv: bool = False,
) -> Path:
    """Resolves the path relative to `cwd` and raises `SandboxViolationError` on a rule violation."""
    base_cwd = Path(cwd).resolve()
    resolved = (base_cwd / target_path).resolve()

    if not allow_outside_cwd and not is_path_inside_cwd(base_cwd, resolved):
        raise SandboxViolationError(
            f'Path "{target_path}" resolves outside workspace cwd ("{cwd}")',
            critical=True,
        )

    if is_sensitive_path(resolved):
        base_name = resolved.name.lower()
        is_dotenv = base_name == ".env" or base_name.startswith(".env.")
        if not (is_dotenv and allow_dotenv):
            raise SandboxViolationError(
                f'Access to sensitive path "{target_path}" is forbidden',
                critical=True,
            )

    return resolved


@dataclass(slots=True)
class RunCommandResult:
    """Result of running a subprocess in the sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class SandboxRunner:
    """Safe executor of shell commands and binaries, supporting Windows PowerShell and POSIX."""

    def __init__(
        self, default_timeout_sec: float = 30.0, max_output_bytes: int = 64 * 1024
    ) -> None:
        self._default_timeout_sec = default_timeout_sec
        self._max_output_bytes = max_output_bytes

    async def run_shell(
        self,
        command: str,
        cwd: str,
        timeout_sec: float | None = None,
        signal: AbortSignal | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> RunCommandResult:
        """Runs the command via `powershell.exe` (Windows) or `/bin/sh` (Linux/macOS)."""
        if sys.platform == "win32":
            return await self.run_binary(
                "powershell.exe",
                ["-NoProfile", "-NonInteractive", "-Command", command],
                cwd=cwd,
                timeout_sec=timeout_sec,
                signal=signal,
                extra_env=extra_env,
            )
        return await self.run_binary(
            "/bin/sh",
            ["-c", command],
            cwd=cwd,
            timeout_sec=timeout_sec,
            signal=signal,
            extra_env=extra_env,
        )

    async def run_binary(
        self,
        program: str,
        args: list[str],
        cwd: str,
        timeout_sec: float | None = None,
        signal: AbortSignal | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> RunCommandResult:
        """Runs an executable directly (e.g. `git`) without an intermediate shell."""
        if signal is not None:
            signal.raise_if_aborted()

        timeout = timeout_sec if timeout_sec is not None else self._default_timeout_sec
        env = {**os.environ, **(extra_env or {})}

        try:
            proc = await asyncio.create_subprocess_exec(
                program,
                *args,
                cwd=cwd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            return RunCommandResult(exit_code=1, stdout="", stderr=str(exc), timed_out=False)

        def _kill_on_abort() -> None:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass

        if signal is not None:
            signal.add_listener(_kill_on_abort)

        timed_out = False
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            timed_out = True
            _kill_on_abort()
            stdout_bytes, stderr_bytes = await proc.communicate()
        finally:
            if signal is not None:
                signal.remove_listener(_kill_on_abort)

        if signal is not None and signal.aborted:
            signal.raise_if_aborted()

        stdout_str = stdout_bytes[: self._max_output_bytes].decode("utf-8", errors="replace")
        stderr_str = stderr_bytes[: self._max_output_bytes].decode("utf-8", errors="replace")

        if timed_out:
            stderr_str = f"{stderr_str}\nCommand timed out after {timeout}s".strip()
            return RunCommandResult(exit_code=124, stdout=stdout_str, stderr=stderr_str, timed_out=True)

        return RunCommandResult(
            exit_code=proc.returncode if proc.returncode is not None else 1,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=False,
        )
