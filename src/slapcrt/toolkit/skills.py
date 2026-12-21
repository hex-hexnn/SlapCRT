"""
Module `slapcrt.toolkit.skills` — lazy discovery and loading of `SKILL.md` packages (`SkillLoader`).

Why do we load skills in two stages (catalog -> `load_skill` on demand)?
Dumping the full documentation of 15 skills into the system prompt at once would eat 20,000+ tokens
at the start of every conversation (problem #4 from the Reddit report). Instead:
1. `format_catalog()` appends only a 1-line table of contents to the prompt (`- name: short description`),
2. Only when the model decides a given skill is needed does it call the `load_skill(name)` tool itself!
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .tool import Tool, ToolContext, ToolExecutionOutput

FRONTMATTER_RE = re.compile(r"^---\r?\n([\s\S]*?)\r?\n---\r?\n?")
KV_RE = re.compile(r"^([a-zA-Z0-9_-]+):\s*(.+)$")


@dataclass(slots=True)
class SkillMetadata:
    name: str
    description: str
    triggers: list[str]
    file_path: Path


class LoadSkillInput(BaseModel):
    name: str = Field(description="Exact name of the skill to load from the skill catalog")


class SkillLoader:
    """Scans `.slapcrt/skills`, `.agents/skills` and `~/.config/slapcrt/skills` for `SKILL.md` files."""

    def __init__(self, cwd: str | Path, extra_roots: list[Path] | None = None) -> None:
        base = Path(cwd)
        self._search_roots = extra_roots or [
            base / ".slapcrt" / "skills",
            base / ".agents" / "skills",
            Path.home() / ".config" / "slapcrt" / "skills",
        ]
        self._skills: dict[str, SkillMetadata] = {}
        self.discover()

    def discover(self) -> list[SkillMetadata]:
        self._skills.clear()
        for root in self._search_roots:
            if not root.exists():
                continue
            for entry in sorted(root.iterdir()):
                if entry.is_dir():
                    skill_md = entry / "SKILL.md"
                    if skill_md.is_file():
                        meta = _parse_skill_frontmatter(skill_md, entry.name)
                        self._skills.setdefault(meta.name, meta)
                elif entry.is_file() and entry.suffix.lower() == ".md":
                    meta = _parse_skill_frontmatter(entry, entry.stem)
                    self._skills.setdefault(meta.name, meta)
        return self.list_skills()

    def list_skills(self) -> list[SkillMetadata]:
        return list(self._skills.values())

    def format_catalog(self) -> str:
        items = self.list_skills()
        if not items:
            return ""
        lines = [
            "## Available Skills (call `load_skill` to read full instructions when relevant)",
            *(f"- {s.name}: {s.description}" for s in items),
        ]
        return "\n".join(lines)

    def match(self, task: str) -> list[SkillMetadata]:
        lower = task.lower()
        matched: list[SkillMetadata] = []
        for s in self.list_skills():
            if s.name.lower() in lower or any(t.lower() in lower for t in s.triggers if t):
                matched.append(s)
        return matched

    def load(self, skill_name: str) -> str:
        skill = self._skills.get(skill_name)
        if skill is None:
            available = ", ".join(s.name for s in self.list_skills())
            raise KeyError(f'Skill "{skill_name}" not found. Available: [{available}]')
        raw = skill.file_path.read_text(encoding="utf-8")
        return FRONTMATTER_RE.sub("", raw).strip()


def create_load_skill_tool(loader: SkillLoader) -> Tool[Any]:
    """Creates the `load_skill` tool, which lets the model read a skill's instructions on the fly."""

    async def _execute(inp: LoadSkillInput, _ctx: ToolContext) -> ToolExecutionOutput:
        try:
            return ToolExecutionOutput(output=loader.load(inp.name))
        except Exception as exc:
            return ToolExecutionOutput(output=str(exc), is_error=True)

    return Tool(
        name="load_skill",
        description="Load full SKILL.md instructions for an installed skill on demand.",
        schema=LoadSkillInput,
        is_concurrency_safe=lambda _inp: True,
        execute=_execute,
        deferred=True,
        category="skills",
    )


def _parse_skill_frontmatter(file_path: Path, fallback_name: str) -> SkillMetadata:
    raw = file_path.read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(raw)

    name = fallback_name
    description = f"Skill {fallback_name}"
    triggers: list[str] = []

    if m:
        for line in m.group(1).splitlines():
            kv = KV_RE.match(line.strip())
            if not kv:
                continue
            key = kv.group(1).lower()
            val = kv.group(2).strip().strip("\"'")
            if key == "name" and val:
                name = val
            elif key == "description" and val:
                description = val
            elif key == "triggers" and val:
                cleaned = val.strip("[]")
                for item in cleaned.split(","):
                    t = item.strip().strip("\"'")
                    if t:
                        triggers.append(t)

    return SkillMetadata(name=name, description=description, triggers=triggers, file_path=file_path)
