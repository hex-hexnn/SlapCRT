"""
Module `slapcrt.toolkit.background` — lifecycle manager for long-running background processes.

Allows the agent to start dev servers, file watchers, or background workers (`bg_start`),
inspect their ring-buffered stdout/stderr logs (`bg_logs`), and stop them cleanly (`bg_stop`).
All managed processes are automatically terminated when:
- the session's `AbortSignal` fires (ESC / Circuit Breaker `HALTED`),
- `stop_all()` is called on runtime shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass

from ..providers.types import AbortSignal


@dataclass(slots=True)
class ManagedProcess:
    """Metadata and handles for a single background subprocess."""

    id: str
    label: str
    command: str
    cwd: str
    process: asyncio.subprocess.Process
    logs: deque[str]
    started_at: float
    reader_task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self.process.returncode is None

    @property
    def status_label(self) -> str:
        if self.process.returncode is None:
            return f"running (pid={self.process.pid})"
        return f"exited (code={self.process.returncode})"


class BackgroundProcessManager:
    """Tracks and cleans up long-running subprocesses with a hard concurrency cap and log ring buffer."""

    def __init__(
        self,
        max_processes: int = 3,
        max_log_lines: int = 200,
    ) -> None:
        self._max_processes = max(1, max_processes)
        self._max_log_lines = max(20, max_log_lines)
        self._processes: dict[str, ManagedProcess] = {}
        self._bound_signals: set[int] = set()

    def active_count(self) -> int:
        return sum(1 for p in self._processes.values() if p.is_running)

    def list_processes(self) -> list[ManagedProcess]:
        return list(self._processes.values())

    def get(self, proc_id: str) -> ManagedProcess | None:
        return self._processes.get(proc_id)

    async def start(
        self,
        command: str,
        cwd: str,
        label: str | None = None,
        signal: AbortSignal | None = None,
    ) -> ManagedProcess:
        """Spawns a shell command in the background and attaches an async log reader."""
        if self.active_count() >= self._max_processes:
            raise RuntimeError(
                f"Background process limit reached ({self._max_processes} active). "
                "Stop an existing process with `bg_stop` first."
            )

        if signal is not None and id(signal) not in self._bound_signals:
            self._bound_signals.add(id(signal))

            def _on_abort() -> None:
                self.kill_all_sync()

            signal.add_listener(_on_abort)

        if sys.platform == "win32":
            proc = await asyncio.create_subprocess_exec(
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
                cwd=cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )

        proc_id = f"bg_{uuid.uuid4().hex[:6]}"
        managed = ManagedProcess(
            id=proc_id,
            label=(label or command[:32]).strip(),
            command=command,
            cwd=cwd,
            process=proc,
            logs=deque(maxlen=self._max_log_lines),
            started_at=time.monotonic(),
        )
        managed.reader_task = asyncio.create_task(self._pump_logs(managed))
        self._processes[proc_id] = managed
        return managed

    async def _pump_logs(self, managed: ManagedProcess) -> None:
        stream = managed.process.stdout
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                managed.logs.append(text)
        except asyncio.CancelledError:
            return
        except Exception:
            return

    def get_logs(self, proc_id: str, tail_lines: int = 40) -> tuple[ManagedProcess, list[str]]:
        managed = self._processes.get(proc_id)
        if managed is None:
            raise KeyError(f'Background process "{proc_id}" not found.')
        n = max(1, min(self._max_log_lines, tail_lines))
        return managed, list(managed.logs)[-n:]

    async def stop(self, proc_id: str) -> tuple[ManagedProcess, list[str]]:
        managed = self._processes.get(proc_id)
        if managed is None:
            raise KeyError(f'Background process "{proc_id}" not found.')

        if managed.is_running:
            with contextlib.suppress(ProcessLookupError, OSError):
                managed.process.terminate()
            try:
                await asyncio.wait_for(managed.process.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError, OSError):
                    managed.process.kill()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(managed.process.wait(), timeout=1.0)

        if managed.reader_task is not None and not managed.reader_task.done():
            managed.reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await managed.reader_task

        return managed, list(managed.logs)[-30:]

    async def stop_all(self) -> None:
        for proc_id in list(self._processes.keys()):
            with contextlib.suppress(Exception):
                await self.stop(proc_id)

    def kill_all_sync(self) -> None:
        """Immediate synchronous kill used from `AbortSignal` callbacks and `runtime.close()`."""
        for managed in self._processes.values():
            if managed.is_running:
                with contextlib.suppress(ProcessLookupError, OSError):
                    managed.process.kill()
            if managed.reader_task is not None and not managed.reader_task.done():
                managed.reader_task.cancel()
