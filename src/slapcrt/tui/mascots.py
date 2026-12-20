"""
Module `slapcrt.tui.mascots` — a Unicode half-block (`▀`) pixel-art engine plus the **Retro CRT** and **Octo-Coder** mascots.

How does `14×24` px pixel-art rendering work in 7 terminal rows?
The upper half-block character `▀` (`U+2580`) fills the top half of a cell with the text color (`color`)
and the bottom half with the background color (`bgcolor`). This lets us combine pixel rows in pairs `(y, y+1)`
and get a sharp, multi-colored `14×24` sprite inside a `rich.text.Text` object.

**Percussive Maintenance (`slap_strike_frames`)** animation:
When a cheap model fails the tests or the user types `/slap`, a pixel-art open hand (`P`) flies in
from the left and hits the side of the CRT monitor's casing with a burst of stars (`S`). The monitor bounces
2 pixels sideways with `> <` glitches on the screen, then returns with a sharpened golden picture (`LOCKED IN!`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from rich.style import Style
from rich.text import Text

from ..core.events import SessionState
from .skins import SlapTheme

PixelFrame = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MascotDefinition:
    id: str
    name: str
    tagline: str
    width: int
    height: int
    build_palette: Callable[[SlapTheme, SessionState, bool], dict[str, str]]
    slap_strike_frames: tuple[PixelFrame, ...]
    state_frames: dict[SessionState, tuple[PixelFrame, ...]]


def get_mascot_reaction_label(state: SessionState, slap_step: int | None) -> str:
    """Reaction label shown in the bottom frame of the mascot panel."""
    if slap_step is not None:
        if slap_step == 0:
            return "GLITCH..."
        if slap_step == 1:
            return "INCOMING!"
        if slap_step == 2:
            return "*SLAP!!*"
        if slap_step == 3:
            return "DEGAUSS!"
        return "LOCKED IN"

    mapping: dict[SessionState, str] = {
        "RUNNING": "WORKING",
        "VALIDATING": "CHECKING",
        "ESCALATING": "ESCALATED",
        "BLOCKED": "AWAITING Y/N",
        "COMPLETED": "DONE!",
        "HALTED": "HALTED",
        "FAILED": "FAILED",
    }
    return mapping.get(state, "READY")


def render_frame_to_rich_text(
    mascot: MascotDefinition,
    frame: PixelFrame,
    theme: SlapTheme,
    state: SessionState,
    is_slap_flash: bool = False,
) -> Text:
    """Converts a two-dimensional `14×24` pixel grid into a 7-row `rich.text.Text` object using `▀` half-blocks."""
    palette = mascot.build_palette(theme, state, is_slap_flash)
    transparent = theme.panel_bg
    out = Text()

    row_count = len(frame)
    width = len(frame[0]) if row_count > 0 else 0

    for y in range(0, row_count, 2):
        if y > 0:
            out.append("\n")
        top_row = frame[y] if y < row_count else ""
        bot_row = frame[y + 1] if (y + 1) < row_count else ""

        for x in range(width):
            top_tok = top_row[x] if x < len(top_row) else "."
            bot_tok = bot_row[x] if x < len(bot_row) else "."
            top_col = palette.get(top_tok, transparent)
            bot_col = palette.get(bot_tok, transparent)

            if top_tok == "." and bot_tok == ".":
                out.append(" ", style=Style(bgcolor=transparent))
            else:
                out.append("▀", style=Style(color=top_col, bgcolor=bot_col))

    return out


# ============================================================================
# 1. RETRO CRT (default mascot: a classic 90s CRT monitor with an LED)
# ============================================================================

_CRT_IDLE_1: PixelFrame = (
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKKKKKKKKKKKKK.L...",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "..LL..DDDDDDDDDDDD..LL..",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

_CRT_IDLE_BOB: PixelFrame = (
    "........................",
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKMMMMMMMMMMKK.L...",
    "..LL.KKKKKKKKKKKKKK.LL..",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "......DDDDDDDDDDDD......",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

_CRT_IDLE_BLINK: PixelFrame = (
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKKKKKKKKKKKKK.L...",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "..LL..DDDDDDDDDDDD..LL..",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

_CRT_RUN_1: PixelFrame = (
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "..LL.KKMMMMMMMMMMKK.....",
    "..LL.KKKKKKKKKKKKKK.L...",
    ".....KKKDDDKKDDGKKK.LL..",
    "......DDDDDDDDDDDD..LL..",
    ".......LL......LL.......",
    "......BBB......LL.......",
    "......LLL.....BBB.......",
    "..............LLL.......",
)

_CRT_RUN_2: PixelFrame = (
    "........................",
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.LL..",
    "...L.KKMMMMMMMMMMKK.LL..",
    "..LL.KKKKKKKKKKKKKK.....",
    "..LL.KKKDDDKKDDGKKK.....",
    "......DDDDDDDDDDDD......",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL..............",
)

_CRT_VAL_1: PixelFrame = (
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMEEMMEEMMMKK.....",
    ".....KKMEEMMEEMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "....LKKKKKKKKKKKKKKL....",
    "....LKKKDDDKKDDGKKKL....",
    "......DDDDDDDDDDDD......",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

_CRT_VAL_2: PixelFrame = (
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMEEMMEEMKK.....",
    ".....KKMMMEEMMEEMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "....LKKKKKKKKKKKKKKL....",
    "....LKKKDDDKKDDGKKKL....",
    "......DDDDDDDDDDDD......",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

# === 5-FRAME PERCUSSIVE SIDE-SLAP ANIMATION (hand `P` hits the side of the monitor!) ===

# Frame 0: The open hand (`P`) winds up from the left, the screen shows slight static
_CRT_SLAP_0: PixelFrame = (
    ".PP...BBBBBBBBBBBB......",
    "PPPP.BKKKKKKKKKKKKD.....",
    "PPPP.KKMMMMMMMMMMKK.....",
    ".PP..KKMMEEMMMMMMKK.....",
    ".....KKMMMMMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKKKKKKKKKKKKK.L...",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "..LL..DDDDDDDDDDDD..LL..",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

# Frame 1: The hand rushes horizontally toward the left wall of the CRT casing (`W` streak)
_CRT_SLAP_1: PixelFrame = (
    "......BBBBBBBBBBBB......",
    "..PP.BKKKKKKKKKKKKD.....",
    "WWPPPKKMMMMMMMMMMKK.....",
    "WWPPPKKMMEEMMEEMMKK.....",
    "..PP.KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKKKKKKKKKKKKK.L...",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "..LL..DDDDDDDDDDDD..LL..",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

# Frame 2: *SLAP!!* The hand hits the casing flat, stars (`S`), the monitor bounces 2 px to the right!
_CRT_SLAP_2: PixelFrame = (
    "....S...BBBBBBBBBBBB.LL.",
    "..S.PP.BKKKKKKKKKKKKDLL.",
    ".WWPPPSKKMMMMMMMMMMKKL..",
    ".WWPPPSKKMMSMMMSMMMKK...",
    "..S.PP.KKMMMSMMSMMMKK...",
    "....S..KKMMMSMMMSMMKK...",
    ".......KKMMMMMMMMMMKK...",
    ".......KKKKKKKKKKKKKK...",
    ".......KKKDDDKKDDGKKK...",
    "........DDDDDDDDDDDD....",
    ".........LL......LL.....",
    "........BBB......BBB....",
    "........................",
    "........................",
)

# Frame 3: Degauss! A golden degaussing line and sharp golden eyes on the screen
_CRT_SLAP_3: PixelFrame = (
    "........................",
    "...S..BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMGGMMGGMMKK.....",
    ".....KKGGGGGGGGGGKK.....",
    ".....KKMMGGMMGGMMKK.....",
    "..LL.KKMMMMMMMMMMKK.LL..",
    "..LL.KKKKKKKKKKKKKK.LL..",
    ".....KKKDDDKKDDGKKK.....",
    "......DDDDDDDDDDDD......",
    ".......LL......LL.......",
    "......BBB......BBB......",
    "......LLL......LLL......",
)

# Frame 4: Picture razor-sharp, ready to work at a higher level
_CRT_SLAP_4: PixelFrame = (
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMGGMMGGMMKK.....",
    ".....KKMMGGMMGGMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKKKKKKKKKKKKK.L...",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "..LL..DDDDDDDDDDDD..LL..",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

_CRT_BLOCKED: PixelFrame = (
    "......BBBBBBBBBBBB..GG..",
    ".....BKKKKKKKKKKKKD..G..",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMEEMMEEMMKK..G..",
    ".....KKMMEEMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "...L.KKKKKKKKKKKKKK.L...",
    "..LL.KKKDDDKKDDGKKK.LL..",
    "..LL..DDDDDDDDDDDD..LL..",
    "........LL....LL........",
    "........LL....LL........",
    ".......BBB....BBB.......",
    ".......LLL....LLL.......",
)

_CRT_DONE_1: PixelFrame = (
    "..LL..BBBBBBBBBBBB..LL..",
    "..LL.BKKKKKKKKKKKKD.LL..",
    "...L.KKMMMMMMMMMMKK.L...",
    ".....KKMMEMMMMEMMKK.....",
    ".....KKMEEMMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKKKKKKKKKKKKK.....",
    ".....KKKDDDKKDDGKKK.....",
    "......DDDDDDDDDDDD......",
    ".......LL......LL.......",
    "......BBB......BBB......",
    "........................",
    "........................",
)

_CRT_DONE_2: PixelFrame = (
    "........................",
    "..LL..BBBBBBBBBBBB..LL..",
    "..LL.BKKKKKKKKKKKKD.LL..",
    "...L.KKMMMMMMMMMMKK.L...",
    ".....KKMMEMMMMEMMKK.....",
    ".....KKMEEMMMEEMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKKKKKKKKKKKKK.....",
    ".....KKKDDDKKDDGKKK.....",
    "......DDDDDDDDDDDD......",
    ".......LL......LL.......",
    "......BBB......BBB......",
    "......LLL......LLL......",
)

_CRT_HALTED: PixelFrame = (
    "........................",
    "........................",
    "......BBBBBBBBBBBB......",
    ".....BKKKKKKKKKKKKD.....",
    ".....KKMMMMMMMMMMKK.....",
    ".....KKMRMRMMRMRMKK.....",
    ".....KKMMRMMLMRMMKK.....",
    ".....KKMRMRMMRMRMKK.....",
    ".....KKMMMMMMMMMMKK.....",
    "....LKKKKKKKKKKKKKKL....",
    "....LKKKDDDKKDDRKKKL....",
    "......DDDDDDDDDDDD......",
    "......BBB......BBB......",
    "......LLL......LLL......",
)


def _crt_palette(theme: SlapTheme, state: SessionState, is_slap_flash: bool) -> dict[str, str]:
    is_slate = theme.id == "clean-slate"
    screen_eye = (
        "#ffffff"
        if is_slap_flash
        else theme.danger_fg
        if state in ("HALTED", "FAILED")
        else theme.success_fg
        if state == "COMPLETED"
        else theme.slap_fg
        if state == "ESCALATING"
        else "#4ea8de"
        if is_slate
        else "#00f5d4"
    )
    return {
        ".": theme.panel_bg,
        "K": "#b0bac9" if is_slate else "#cfc6b0",
        "B": "#dce3ed" if is_slate else "#f2ece0",
        "D": "#778394" if is_slate else "#8c826e",
        "M": "#10232b",
        "E": screen_eye,
        "L": "#525068",
        "G": "#3fb950" if state == "COMPLETED" else "#ffd166",
        "P": "#ffb703",
        "W": "#ffe066" if is_slap_flash else theme.slap_fg,
        "S": "#ffffff",
        "R": theme.danger_fg,
    }


RETRO_CRT_MASCOT = MascotDefinition(
    id="crt",
    name="Retro CRT",
    tagline="90s CRT monitor ready for percussive maintenance",
    width=24,
    height=14,
    build_palette=_crt_palette,
    slap_strike_frames=(_CRT_SLAP_0, _CRT_SLAP_1, _CRT_SLAP_2, _CRT_SLAP_3, _CRT_SLAP_4),
    state_frames={
        "IDLE": (_CRT_IDLE_1, _CRT_IDLE_1, _CRT_IDLE_BOB, _CRT_IDLE_BLINK),
        "RUNNING": (_CRT_RUN_1, _CRT_RUN_2),
        "VALIDATING": (_CRT_VAL_1, _CRT_VAL_2),
        "ESCALATING": (_CRT_SLAP_3, _CRT_SLAP_4),
        "BLOCKED": (_CRT_BLOCKED, _CRT_IDLE_1),
        "PAUSED": (_CRT_IDLE_BLINK,),
        "COMPLETED": (_CRT_DONE_1, _CRT_DONE_2),
        "HALTED": (_CRT_HALTED,),
        "FAILED": (_CRT_HALTED,),
    },
)


# ============================================================================
# 2. OCTO-CODER (a programmer octopus in studio headphones)
# ============================================================================

_OCTO_IDLE_1: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKEHKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "....KK..KK..KK..KK......",
    "...KK...KK..KK...KK.....",
    "..KK...KK....KK...KK....",
    "..DD...DD....DD...DD....",
)

_OCTO_IDLE_WIGGLE: PixelFrame = (
    "........................",
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKEHKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "...KK...KK..KK...KK.....",
    "..DD...KK....KK...DD....",
    ".......DD....DD.........",
)

_OCTO_IDLE_BLINK: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKKKKKKKKKKKD......",
    ".....KKDDKKKKKDDKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "....KK..KK..KK..KK......",
    "...KK...KK..KK...KK.....",
    "..KK...KK....KK...KK....",
    "..DD...DD....DD...DD....",
)

_OCTO_RUN_1: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKHEKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    "....KKKKKKKKKKKKKD......",
    "...DD..KK....KK..KK.....",
    "......DD......KK..DD....",
    "..............DD........",
    "........................",
)

_OCTO_RUN_2: PixelFrame = (
    "........................",
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKHEKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKK......",
    "....KK..KK....KK..DD....",
    "...DD...DD....DD........",
    "........................",
)

_OCTO_VAL_1: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKHEKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    ".....KK.KK..KK.KK.......",
    ".....DD.KK..KK.DD.......",
    "........DD..DD..........",
    "........................",
)

_OCTO_VAL_2: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKEHKKKKKHKKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    ".....KK.KK..KK.KK.......",
    ".....DD.KK..KK.DD.......",
    "........DD..DD..........",
    "........................",
)

_OCTO_SLAP_0: PixelFrame = (
    ".PP...HHHHHHHHHH........",
    "PPPP.HHBBBBBBBBHH.......",
    "PPPPGGKKKKKKKKKKGG......",
    ".PP.GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKHEKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "....KK..KK..KK..KK......",
    "...KK...KK..KK...KK.....",
    "..KK...KK....KK...KK....",
    "..DD...DD....DD...DD....",
)

_OCTO_SLAP_1: PixelFrame = (
    ".......HHHHHHHHHH.......",
    "..PP..HHBBBBBBBBHH......",
    "WWPPPGGKKKKKKKKKKGG.....",
    "WWPPPGGKKKKKKKKKKGG.....",
    "..PP..KKKKKKKKKKKKD.....",
    "......KKEEKKKKKEEKD.....",
    "......KKEHKKKKKHEKD.....",
    ".......KKKKKKKKKKD......",
    "........KKKKKKKKD.......",
    "......KKKKKKKKKKKKD.....",
    ".....KK..KK..KK..KK.....",
    "....KK...KK..KK...KK....",
    "...DD...DD....DD...DD...",
    "........................",
)

_OCTO_SLAP_2: PixelFrame = (
    "....S...HHHHHHHHHH......",
    "..S.PP.HHBBBBBBBBHH.....",
    ".WWPPPSGKKKKKKKKKKGG....",
    ".WWPPPSGKKKKKKKKKKGG....",
    "..S.PP..KKKKKKKKKKKKD...",
    "....S..KKSKKKKKKKSKD....",
    ".......KKKKSKKKSKKKD....",
    "........KKKKKKKKKKD.....",
    ".........KKKKKKKKD......",
    ".....KKKKKKKKKKKKKKK....",
    "....DD..KK......KK..DD..",
    ".......DD........DD.....",
    "........................",
    "........................",
)

_OCTO_SLAP_3: PixelFrame = (
    "........................",
    "...S..HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKGGKKKKKGGKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "...KK...KK..KK...KK.....",
    "..KK...KK....KK...KK....",
    "..DD...DD....DD...DD....",
    "........................",
)

_OCTO_SLAP_4: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKGGKKKKKGGKD......",
    ".....KKEHKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "....KK..KK..KK..KK......",
    "...KK...KK..KK...KK.....",
    "..DD...DD....DD...DD....",
    "........................",
)

_OCTO_BLOCKED: PixelFrame = (
    "......HHHHHHHHHH...GG...",
    ".....HHBBBBBBBBHH...G...",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG..G...",
    ".....KKKKKKKKKKKKD......",
    ".....KKEEKKKKKEEKD......",
    ".....KKEHKKKKKHEKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "....KK..KK..KK..KK......",
    "...KK...KK..KK...KK.....",
    "..KK...KK....KK...KK....",
    "..DD...DD....DD...DD....",
)

_OCTO_DONE_1: PixelFrame = (
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    "..DD.KKEEKKKKKEEKD.DD...",
    "...KK.KKKKKKKKKKD.KK....",
    "....KKKKKKKKKKKKKK......",
    ".....KKKKKKKKKKKKD......",
    ".......KK....KK.........",
    "......DD......DD........",
    "........................",
    "........................",
    "........................",
)

_OCTO_DONE_2: PixelFrame = (
    "........................",
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    "..DD.KKEEKKKKKEEKD.DD...",
    "...KK.KKKKKKKKKKD.KK....",
    "....KKKKKKKKKKKKKK......",
    ".....KKKKKKKKKKKKD......",
    ".......KK....KK.........",
    "......DD......DD........",
    "........................",
    "........................",
)

_OCTO_HALTED: PixelFrame = (
    "........................",
    "........................",
    "......HHHHHHHHHH........",
    ".....HHBBBBBBBBHH.......",
    "....GGKKKKKKKKKKGG......",
    ".....KKKKKKKKKKKKD......",
    ".....KKRRKKKKKRRKD......",
    ".....KKRRKKKKKRRKD......",
    "......KKKKKKKKKKD.......",
    ".......KKKKKKKKD........",
    ".....KKKKKKKKKKKKD......",
    "....DDDDDDDDDDDDDD......",
    "........................",
    "........................",
)


def _octo_palette(theme: SlapTheme, state: SessionState, is_slap_flash: bool) -> dict[str, str]:
    is_slate = theme.id == "clean-slate"
    is_neon = theme.id == "cyber-neon"
    return {
        ".": theme.panel_bg,
        "K": "#4ea8de" if is_slate else "#c77dff" if is_neon else "#e85d75",
        "B": "#8ecae6" if is_slate else "#e0aaff" if is_neon else "#ff9eb0",
        "D": "#2a6f97" if is_slate else "#7b2cbf" if is_neon else "#b0324c",
        "E": theme.success_fg if state == "COMPLETED" else "#ffffff",
        "H": "#2c3545",
        "G": "#ffd166",
        "P": "#ffb703",
        "W": "#ffe066" if is_slap_flash else theme.slap_fg,
        "S": "#ffffff",
        "R": theme.danger_fg,
    }


OCTO_CODER_MASCOT = MascotDefinition(
    id="octo",
    name="Octo-Coder",
    tagline="Multi-tasking coding octopus in studio headphones",
    width=24,
    height=14,
    build_palette=_octo_palette,
    slap_strike_frames=(_OCTO_SLAP_0, _OCTO_SLAP_1, _OCTO_SLAP_2, _OCTO_SLAP_3, _OCTO_SLAP_4),
    state_frames={
        "IDLE": (_OCTO_IDLE_1, _OCTO_IDLE_1, _OCTO_IDLE_WIGGLE, _OCTO_IDLE_BLINK),
        "RUNNING": (_OCTO_RUN_1, _OCTO_RUN_2),
        "VALIDATING": (_OCTO_VAL_1, _OCTO_VAL_2),
        "ESCALATING": (_OCTO_SLAP_3, _OCTO_SLAP_4),
        "BLOCKED": (_OCTO_BLOCKED, _OCTO_IDLE_1),
        "PAUSED": (_OCTO_IDLE_BLINK,),
        "COMPLETED": (_OCTO_DONE_1, _OCTO_DONE_2),
        "HALTED": (_OCTO_HALTED,),
        "FAILED": (_OCTO_HALTED,),
    },
)

MASCOTS: dict[str, MascotDefinition] = {
    "crt": RETRO_CRT_MASCOT,
    "octo": OCTO_CODER_MASCOT,
}

DEFAULT_MASCOT_ID = "crt"


def get_mascot(mascot_id: str | None = None) -> MascotDefinition:
    if mascot_id and mascot_id in MASCOTS:
        return MASCOTS[mascot_id]
    return MASCOTS[DEFAULT_MASCOT_ID]
