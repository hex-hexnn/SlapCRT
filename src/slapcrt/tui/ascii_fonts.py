"""
Module `slapcrt.tui.ascii_fonts` — dual-tone **Cyber Slant** ASCII banner for `SLAPCRT`.

A clean, 5-row logo (`SLAP` in the primary accent color + `CRT` in the Slap accent color)
with an optional `─── CODING AGENT ───` tagline, sized to match the mascot frame (`height: 9`).
"""

from __future__ import annotations

from typing import Literal

from rich.style import Style
from rich.text import Text

HeaderVariant = Literal["cyber-slant"]

HEADER_VARIANTS: tuple[HeaderVariant, ...] = ("cyber-slant",)

# 5-row Cyber Slant glyphs (total width: 46 chars)
SLANT_SLAP: tuple[str, ...] = (
    "   _____ __    ___    ____ ",
    "  / ___// /   /   |  / __ \\",
    "  \\__ \\/ /   / /| | / /_/ /",
    " ___/ / /___/ ___ |/ ____/",
    "/____/_____/_/  |_/_/    ",
)

SLANT_CRT: tuple[str, ...] = (
    " __________  ______",
    "/ ____/ __ \\/_  __/",
    " /   / /_/ / / /   ",
    " /___/ _, _/ / /    ",
    "\\____/_/ |_| /_/     ",
)


def pick_next_random_variant(_current: HeaderVariant | None = None) -> HeaderVariant:
    """Returns the single active header variant (`cyber-slant`)."""
    return "cyber-slant"


def render_slapcrt_banner(
    font: str = "slant",
    accent_color: str = "#ff3b6b",
    slap_color: str = "#ffb703",
    tagline: str | None = None,
    tagline_color: str | None = None,
) -> Text:
    """Builds a dual-tone `rich.text.Text` banner (`SLAP` in primary accent + `CRT` in Slap accent).

    Uses `justify="left"` and `no_wrap=True` so Rich does NOT strip leading/trailing spaces
    from the slanted ASCII art; whole-block centering is handled by `Align.center(...)` in `app.py`.
    """
    _ = font
    banner_width = len(SLANT_SLAP[0]) + len(SLANT_CRT[0])
    out = Text(justify="left", no_wrap=True)
    for idx in range(len(SLANT_SLAP)):
        if idx > 0:
            out.append("\n")
        out.append(SLANT_SLAP[idx], style=Style(color=accent_color, bold=True))
        out.append(SLANT_CRT[idx], style=Style(color=slap_color, bold=True))

    if tagline:
        out.append(f"\n{tagline.center(banner_width)}", style=Style(color=tagline_color or "#8d869c"))

    return out
