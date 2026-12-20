"""
Module `slapcrt.core.persistence.checkpoint` — automatic Git snapshots (`GitCheckpointer`).

When the `Circuit Breaker` kill switch fires (`HALTED`, e.g. after exceeding the budget or
attempting an unsafe command), we don't want to lose the agent's previous valid work.
`GitCheckpointer` then makes a local commit `[slapcrt] halt:<reason>` and returns its 40-character
SHA hash, enabling a safe resume (`--resume`).
"""

from __future__ import annotations

from ...toolkit.sandbox import SandboxRunner


class GitCheckpointer:
    """Creates and restores Git checkpoints in the project's working directory."""

    def __init__(self, cwd: str, runner: SandboxRunner | None = None) -> None:
        self._cwd = cwd
        self._runner = runner or SandboxRunner()

    async def is_git_repo(self) -> bool:
        res = await self._runner.run_binary(
            "git", ["rev-parse", "--is-inside-work-tree"], cwd=self._cwd
        )
        return res.exit_code == 0 and res.stdout.strip() == "true"

    async def create_checkpoint(self, label: str = "checkpoint") -> str | None:
        if not await self.is_git_repo():
            return None

        await self._runner.run_binary("git", ["add", "-A"], cwd=self._cwd)
        commit_res = await self._runner.run_binary(
            "git",
            [
                "-c",
                "user.name=SlapCRT Harness",
                "-c",
                "user.email=bot@slapcrt.dev",
                "commit",
                "--allow-empty",
                "--no-gpg-sign",
                "-m",
                f"[slapcrt] {label}",
            ],
            cwd=self._cwd,
        )
        if commit_res.exit_code != 0:
            return None

        sha_res = await self._runner.run_binary("git", ["rev-parse", "HEAD"], cwd=self._cwd)
        if sha_res.exit_code != 0:
            return None
        return sha_res.stdout.strip()

    async def restore_checkpoint(self, sha: str) -> bool:
        if not await self.is_git_repo():
            return False
        res = await self._runner.run_binary("git", ["checkout", sha], cwd=self._cwd)
        return res.exit_code == 0
