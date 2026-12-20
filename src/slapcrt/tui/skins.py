"""
Module `slapcrt.tui.skins` — TUI color theme definitions.

Available themes (hot-swappable via `/themes <id>` or `--theme`):
- `obsidian-amber` (default): dark graphite `#0d0d11`, electric coral `#ff3b6b`, and amber slap `#ffb703`,
- `cyber-neon`: synthwave violet `#090514`, magenta `#ff007f`, and cyan `#00f5d4`,
- `clean-slate`: understated engineering palette (blue `#4ea8de` and emerald `#3fb950`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class SlapTheme:
    id: str
    label: str
    tagline: str
    bg: str
    panel_bg: str
    fg: str
    muted_fg: str
    accent_fg: str
    slap_fg: str
    success_fg: str
    danger_fg: str
    border_style: Literal["heavy", "double", "round", "solid"]
    slap_frames: tuple[str, str, str]
    slap_verb: str


SLAP_THEMES: dict[str, SlapTheme] = {
    "obsidian-amber": SlapTheme(
        id="obsidian-amber",
        label="Obsidian Amber",
        tagline="High-contrast retro terminal with coral & amber accents",
        bg="#0d0d11",
        panel_bg="#16161e",
        fg="#f2e9e4",
        muted_fg="#8d869c",
        accent_fg="#ff3b6b",
        slap_fg="#ffb703",
        success_fg="#2ec4b6",
        danger_fg="#ff1654",
        border_style="heavy",
        slap_frames=("[  ====> ]", "[ ===>>> ]", "[ *SLAP* ]"),
        slap_verb="CRT SLAPPED",
    ),
    "cyber-neon": SlapTheme(
        id="cyber-neon",
        label="Cyber Neon",
        tagline="Synthwave violet, hot magenta & phosphor cyan",
        bg="#090514",
        panel_bg="#140c29",
        fg="#f8f7ff",
        muted_fg="#9381ff",
        accent_fg="#ff007f",
        slap_fg="#00f5d4",
        success_fg="#00bbf9",
        danger_fg="#ff0a54",
        border_style="double",
        slap_frames=("[  ///   ]", "[ ////>> ]", "[ *ZAP!* ]"),
        slap_verb="PERCUSSIVE JOLT",
    ),
    "clean-slate": SlapTheme(
        id="clean-slate",
        label="Clean Slate",
        tagline="Minimalist slate-blue & emerald engineering palette",
        bg="#12161f",
        panel_bg="#1b2230",
        fg="#e6edf3",
        muted_fg="#7d8590",
        accent_fg="#4ea8de",
        slap_fg="#f4a261",
        success_fg="#3fb950",
        danger_fg="#f85149",
        border_style="round",
        slap_frames=("[TAP .  ]", "[TAP .. ]", "[SLAP >>]"),
        slap_verb="TIER ESCALATED",
    ),
}

DEFAULT_THEME_ID = "obsidian-amber"


def get_theme(theme_id: str | None = None) -> SlapTheme:
    if theme_id and theme_id in SLAP_THEMES:
        return SLAP_THEMES[theme_id]
    return SLAP_THEMES[DEFAULT_THEME_ID]
