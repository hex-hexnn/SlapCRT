"""
Module `slapcrt.tui.app` — main terminal application built with **Textual**.

Implements the layout, visual design, and interactive behavior of the SlapCRT terminal UI:
1. **Top row (`height: 9`)**:
   - Left (`width: 28, height: 9`): animated mascot panel (`RETRO CRT` by default, switchable to
     `OCTO-CODER` via `/mascot octo`) with a 5-frame open-palm side-slap animation
     (`GLITCH... -> INCOMING! -> *SLAP!!* -> DEGAUSS! -> LOCKED IN`).
   - Right (`height: 9`, matching the CRT frame height): Cyber Slant dual-tone ASCII banner (`SLAP` + `CRT`)
     with live session telemetry.
2. **Conditional `SlapBanner`**: appears only after an escalation / `/slap` trigger (no empty gap under the header).
3. **`Session feed` (`VerticalScroll`)**:
   - **Sticky auto-scroll**: while the user is at the bottom, the view stays pinned and scrolls
     alongside live streamed responses (`streaming_text`).
   - When the user scrolls up (mouse wheel or `PageUp`), auto-scroll detaches so it doesn't interrupt reading.
   - Submitting a new prompt immediately jumps back to the bottom and re-pins the view.
4. **Conditional `DiffPreview` and `DecisionCard` (`[Y]` / `[N]`) panels**.
5. **Bottom `Input` bar** (`ESC` = Circuit Breaker Halt, `PgUp`/`PgDn` = scroll, `/quit` or `Ctrl+C` = exit).
"""

from __future__ import annotations

import asyncio
import re

from rich.align import Align
from rich.console import Group, RenderableType
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.timer import Timer
from textual.widgets import Input, Static

from .ascii_fonts import HeaderVariant, pick_next_random_variant, render_slapcrt_banner
from .client import HarnessClient, HarnessUiSnapshot
from .commands import handle_slash_command
from .mascots import get_mascot_reaction_label, render_frame_to_rich_text

_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(1, max_len - 1)] + "…"


def _render_markdown_with_code(text: str, fg_color: str, bg_color: str) -> list[RenderableType]:
    """Splits assistant text into plain paragraphs and syntax-highlighted `Syntax` code blocks."""
    parts: list[RenderableType] = []
    pos = 0
    for match in _FENCED_CODE_RE.finditer(text):
        before = text[pos : match.start()]
        if before.strip():
            parts.append(Text(before.rstrip() + "\n", style=Style(color=fg_color)))
        lang = match.group(1).strip() or "text"
        code_body = match.group(2).rstrip("\n")
        parts.append(
            Syntax(
                code_body,
                lang,
                theme="monokai",
                line_numbers=True,
                word_wrap=True,
                background_color=bg_color,
            )
        )
        parts.append(Text(""))
        pos = match.end()

    tail = text[pos:]
    if tail.strip() or not parts:
        parts.append(Text(tail.rstrip() + "\n", style=Style(color=fg_color)))
    return parts


class SlapCrtApp(App[None]):
    """Full-screen SlapCRT harness TUI built on Textual."""

    CSS = """
    Screen {
        layout: vertical;
        padding: 0;
        overflow: hidden;
    }
    #header_row {
        height: 9;
        width: 100%;
        overflow: hidden;
    }
    #mascot_box {
        width: 28;
        height: 9;
        content-align: center middle;
        padding: 0 1;
        margin-right: 1;
        overflow: hidden;
    }
    #status_box {
        width: 1fr;
        height: 9;
        content-align: center middle;
        padding: 0 1;
        overflow: hidden;
    }
    #slap_banner {
        height: 3;
        width: 100%;
        padding: 0 1;
        overflow: hidden;
        display: none;
    }
    #session_feed {
        height: 1fr;
        width: 100%;
        padding: 1 1;
        overflow-x: hidden;
        overflow-y: auto;
    }
    #diff_box {
        height: 4;
        width: 100%;
        padding: 0 1;
        overflow: hidden;
        display: none;
    }
    #decision_box {
        height: 5;
        width: 100%;
        padding: 0 1;
        overflow: hidden;
        display: none;
    }
    #prompt_input {
        height: 3;
        width: 100%;
        padding: 0 1;
        overflow: hidden;
    }
    """

    BINDINGS = [
        Binding("escape", "halt_session", "Halt", priority=True),
        Binding("ctrl+c", "emergency_quit", "Quit", priority=True),
        Binding("ctrl+l", "redraw_screen", "Redraw", show=False),
        Binding("pageup", "scroll_feed_up", "Scroll Up", show=False),
        Binding("pagedown", "scroll_feed_down", "Scroll Down", show=False),
    ]

    def __init__(
        self,
        client: HarnessClient,
        forced_header_variant: HeaderVariant | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self._forced_variant = forced_header_variant
        self._header_variant: HeaderVariant = forced_header_variant or pick_next_random_variant()
        self._last_turn_count = client.get_snapshot().usage.turns

        # Mascot animation, success celebration, and Slap banner state
        self._loop_tick = 0
        self._slap_step: int | None = None
        self._banner_frame_idx = 2
        self._last_slap_ts: int | None = None
        self._last_session_state = client.get_snapshot().state
        self._is_celebrating = False
        self._celebration_task: asyncio.Task[None] | None = None
        self._is_resizing = False
        self._resize_timer: Timer | None = None
        self._viewport_width: int = 0

        # Flag pinning the chat view to the bottom (sticky auto-scroll)
        self.sticky_bottom = True
        self._unsub: object | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="header_row"):
            yield Static(id="mascot_box")
            yield Static(id="status_box")
        yield Static(id="slap_banner")
        with VerticalScroll(id="session_feed"):
            yield Static(id="feed_content")
        yield Static(id="diff_box")
        yield Static(id="decision_box")
        yield Input(placeholder="Describe coding task or enter /help...", id="prompt_input")

    def on_mount(self) -> None:
        self._unsub = self.client.subscribe(self._on_client_change)
        # Mascot breathing/idle animation loop every 320 ms
        self.set_interval(0.32, self._tick_ambient_animation)
        self._refresh_all(scroll_if_sticky=True)
        self.query_one("#prompt_input", Input).focus()

    def _on_client_change(self) -> None:
        self._handle_snapshot_update()

    def _handle_snapshot_update(self) -> None:
        snap = self.client.get_snapshot()

        # Randomly rotate header variant after each completed conversation turn
        if self._forced_variant is None and snap.usage.turns != self._last_turn_count:
            self._last_turn_count = snap.usage.turns
            self._header_variant = pick_next_random_variant(self._header_variant)

        # Detect transition to COMPLETED -> short 2.5s success animation instead of an infinite loop
        if snap.state == "COMPLETED" and self._last_session_state != "COMPLETED":
            if self._celebration_task is not None and not self._celebration_task.done():
                self._celebration_task.cancel()
            self._is_celebrating = True
            self._celebration_task = asyncio.create_task(self._play_success_celebration())
        elif snap.state != "COMPLETED":
            if self._celebration_task is not None and not self._celebration_task.done():
                self._celebration_task.cancel()
            self._is_celebrating = False
        self._last_session_state = snap.state

        # Detect new Slap trigger -> start 5-frame mascot animation + 3-frame banner
        if snap.last_slap_banner and snap.last_slap_banner.timestamp != self._last_slap_ts:
            self._last_slap_ts = snap.last_slap_banner.timestamp
            asyncio.create_task(self._play_slap_strike_sequence())

        self._refresh_all(scroll_if_sticky=True)

    async def _play_success_celebration(self) -> None:
        """Plays a brief (2.5 s) celebration animation after task completion, then returns mascot to IDLE."""
        try:
            await asyncio.sleep(2.5)
            self._is_celebrating = False
            self._render_mascot(self.client.get_snapshot())
        except asyncio.CancelledError:
            pass

    async def _play_slap_strike_sequence(self) -> None:
        """Plays the 5-frame percussive side-slap and mascot reaction sequence."""
        self._banner_frame_idx = 0
        for step in range(5):
            self._slap_step = step
            if step == 1:
                self._banner_frame_idx = 1
            elif step >= 2:
                self._banner_frame_idx = 2
            self._refresh_header_and_banner(self.client.get_snapshot())
            await asyncio.sleep(0.16)
        self._slap_step = None
        self._refresh_header_and_banner(self.client.get_snapshot())

    def _tick_ambient_animation(self) -> None:
        if self._slap_step is not None or self._is_resizing:
            return
        self._loop_tick += 1
        snap = self.client.get_snapshot()
        self._render_mascot(snap)

    def on_resize(self, event: events.Resize) -> None:
        """Prevents ConPTY / Windows Terminal rendering artifacts during window resize.

        Pauses mascot animation while dragging the window border and forces a full layout
        recalculation and screen repaint once the size settles.
        """
        self._viewport_width = event.size.width
        self._is_resizing = True
        if self._resize_timer is not None:
            self._resize_timer.stop()
        self._resize_timer = self.set_timer(0.14, self._finish_resize)

    def _finish_resize(self) -> None:
        self._is_resizing = False
        self._resize_timer = None
        self._refresh_all(scroll_if_sticky=False)
        self.refresh(repaint=True, layout=True)

    def action_redraw_screen(self) -> None:
        self._refresh_all(scroll_if_sticky=False)
        self.refresh(repaint=True, layout=True)

    # ========================================================================
    # Keyboard handling, scrolling, and prompt submission
    # ========================================================================

    def on_key(self, event: events.Key) -> None:
        snap = self.client.get_snapshot()
        # Capture Y, A (Always in session), and N keys when a Human-in-the-Loop decision card is active
        if snap.pending_permission is not None:
            key_l = event.key.lower()
            if key_l == "y":
                event.stop()
                self.client.resolve_permission(True, allow_always=False)
                self.query_one("#prompt_input", Input).focus()
            elif key_l == "a":
                event.stop()
                self.client.resolve_permission(True, allow_always=True)
                self.query_one("#prompt_input", Input).focus()
            elif key_l == "n":
                event.stop()
                self.client.resolve_permission(False)
                self.query_one("#prompt_input", Input).focus()

    def on_mouse_scroll_up(self, _event: events.MouseScrollUp) -> None:
        # User scrolled up -> detach auto-scroll so we don't interrupt reading
        self.sticky_bottom = False

    def on_mouse_scroll_down(self, _event: events.MouseScrollDown) -> None:
        feed = self.query_one("#session_feed", VerticalScroll)
        # If scrolled back to the bottom -> re-pin the view
        if feed.scroll_y >= max(0, feed.max_scroll_y - 2):
            self.sticky_bottom = True

    def action_scroll_feed_up(self) -> None:
        self.sticky_bottom = False
        feed = self.query_one("#session_feed", VerticalScroll)
        feed.scroll_relative(y=-6, animate=False)

    def action_scroll_feed_down(self) -> None:
        feed = self.query_one("#session_feed", VerticalScroll)
        feed.scroll_relative(y=6, animate=False)
        if feed.scroll_y >= max(0, feed.max_scroll_y - 2):
            self.sticky_bottom = True

    async def action_halt_session(self) -> None:
        await self.client.trigger_halt("ESC Circuit Breaker Halt triggered")

    async def action_emergency_quit(self) -> None:
        await self.client.trigger_halt("Ctrl+C emergency stop")
        self.exit()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return

        if text in ("/quit", "/exit"):
            self.exit()
            return

        # Submitting a new prompt ALWAYS jumps back to the bottom and pins the view
        self.sticky_bottom = True
        self.sticky_bottom = True
        feed = self.query_one("#session_feed", VerticalScroll)
        feed.scroll_end(animate=False)

        async def _dispatch() -> None:
            handled = await handle_slash_command(text, self.client)
            if not handled:
                await self.client.run_prompt(text)

        asyncio.create_task(_dispatch())

    # ========================================================================
    # Panel rendering
    # ========================================================================

    def _refresh_all(self, scroll_if_sticky: bool = False) -> None:
        snap = self.client.get_snapshot()
        theme = snap.theme
        self.styles.background = theme.bg

        self._refresh_header_and_banner(snap)
        self._render_feed(snap, scroll_if_sticky=scroll_if_sticky)
        self._render_diff(snap)
        self._render_decision_card(snap)
        self._render_prompt_box(snap)

    def _refresh_header_and_banner(self, snap: HarnessUiSnapshot) -> None:
        self._render_mascot(snap)
        self._render_status_bar(snap)
        self._render_slap_banner(snap)

    def _render_mascot(self, snap: HarnessUiSnapshot) -> None:
        box = self.query_one("#mascot_box", Static)
        theme = snap.theme
        mascot = snap.mascot

        effective_state = (
            "IDLE" if (snap.state == "COMPLETED" and not self._is_celebrating) else snap.state
        )

        if self._slap_step is not None:
            frames = mascot.slap_strike_frames
            frame = frames[min(self._slap_step, len(frames) - 1)]
        else:
            s_frames = mascot.state_frames.get(effective_state) or mascot.state_frames["IDLE"]
            frame = s_frames[self._loop_tick % len(s_frames)]

        is_flash = self._slap_step == 2
        reaction = get_mascot_reaction_label(effective_state, self._slap_step)

        border_col = (
            "#ffffff"
            if is_flash
            else theme.slap_fg
            if (self._slap_step is not None or effective_state == "ESCALATING")
            else theme.danger_fg
            if effective_state in ("HALTED", "FAILED")
            else theme.success_fg
            if effective_state == "COMPLETED"
            else theme.accent_fg
        )

        box.styles.background = theme.panel_bg
        box.styles.border = (theme.border_style, border_col)
        box.border_title = f" {mascot.name.upper()} "
        box.border_subtitle = f" {reaction} "
        box.update(
            render_frame_to_rich_text(
                mascot=mascot,
                frame=frame,
                theme=theme,
                state=effective_state,
                is_slap_flash=is_flash,
            )
        )

    def _render_status_bar(self, snap: HarnessUiSnapshot) -> None:
        box = self.query_one("#status_box", Static)
        theme = snap.theme
        total_tok = snap.usage.tokens_in + snap.usage.tokens_out
        budget_txt = (
            f"${snap.usage.cost_usd:.3f}/${snap.budget_max_usd:.2f}"
            if snap.budget_max_usd
            else f"${snap.usage.cost_usd:.3f}"
        )
        state_col = (
            theme.danger_fg
            if snap.state in ("HALTED", "FAILED")
            else theme.slap_fg
            if snap.state == "ESCALATING"
            else theme.success_fg
            if snap.state == "COMPLETED"
            else theme.accent_fg
        )

        box.styles.background = theme.panel_bg
        box.styles.border = (theme.border_style, theme.accent_fg)
        box.border_title = " SLAPCRT // CODING AGENT "
        box.border_subtitle = ""

        # Responsiveness on narrow windows: prevents `height: 9` overflow and rendering artifacts
        win_w = self._viewport_width or (self.size.width if self.size.width > 0 else 120)
        mascot_box = self.query_one("#mascot_box", Static)
        mascot_box.styles.display = "none" if win_w < 74 else "block"

        telemetry = Text()
        telemetry.append(f"[{snap.state}] ", style=Style(color=state_col, bold=True))
        telemetry.append(f"Slap: L{snap.escalation_level} ", style=Style(color=theme.slap_fg))
        telemetry.append(f"({snap.approval_mode})\n", style=Style(color=theme.muted_fg))
        telemetry.append(f"{_truncate(snap.current_model, 22)}\n", style=Style(color=theme.fg))
        telemetry.append(
            f"Turns: {snap.usage.turns} | {total_tok} tok\n", style=Style(color=theme.fg)
        )
        telemetry.append(f"Cost: {budget_txt}\n", style=Style(color=theme.fg))
        telemetry.append(
            f"Theme: {_truncate(theme.id, 16)}\n", style=Style(color=theme.muted_fg)
        )
        telemetry.append("ESC = Halt | Ctrl+L = Redraw\n", style=Style(color=theme.muted_fg))
        telemetry.append(snap.session_id, style=Style(color=theme.muted_fg))

        if win_w < 108:
            # Compact layout for narrower windows (avoids overflowing the 46-column logo)
            box.update(Align.center(telemetry))
            return

        logo = render_slapcrt_banner(
            accent_color=theme.accent_fg,
            slap_color=theme.slap_fg,
            tagline="─── CODING AGENT ───",
            tagline_color=theme.muted_fg,
        )

        grid = Table.grid(expand=True)
        grid.add_column(ratio=1, justify="center", vertical="middle")
        grid.add_column(width=28, justify="left", vertical="middle")
        grid.add_row(Align.center(logo), telemetry)
        box.update(grid)

    def _render_slap_banner(self, snap: HarnessUiSnapshot) -> None:
        banner_box = self.query_one("#slap_banner", Static)
        info = snap.last_slap_banner
        if info is None:
            banner_box.styles.display = "none"
            return

        theme = snap.theme
        banner_box.styles.display = "block"
        banner_box.styles.background = theme.panel_bg
        banner_box.styles.border = (theme.border_style, theme.slap_fg)

        ascii_slap = theme.slap_frames[min(self._banner_frame_idx, 2)]
        txt = Text()
        txt.append(f"{ascii_slap} ", style=Style(color=theme.slap_fg, bold=True))
        txt.append(
            f"{theme.slap_verb} → LEVEL {info.level} ({info.to_model})  ",
            style=Style(color=theme.slap_fg, bold=True),
        )
        txt.append(info.trigger[:60], style=Style(color=theme.muted_fg))
        banner_box.update(txt)

    def _render_feed(self, snap: HarnessUiSnapshot, scroll_if_sticky: bool) -> None:
        feed_scroll = self.query_one("#session_feed", VerticalScroll)
        feed_content = self.query_one("#feed_content", Static)
        theme = snap.theme

        feed_scroll.styles.background = theme.bg
        feed_scroll.styles.border = (theme.border_style, theme.muted_fg)
        feed_scroll.border_title = " Session feed "

        if not snap.feed and not snap.streaming_text:
            feed_content.update(
                Text(
                    "Ready. Enter a coding task, run a command with !<cmd> or /run, or type /help (/slap, /reset, /mascot, /themes, /gates, /budget, /halt).",
                    style=Style(color=theme.muted_fg),
                )
            )
            return

        blocks: list[RenderableType] = []
        for item in snap.feed:
            title_col = (
                theme.danger_fg
                if item.is_error
                else theme.slap_fg
                if item.kind == "escalation"
                else theme.success_fg
                if item.kind == "validation"
                else theme.accent_fg
                if item.kind == "user"
                else theme.muted_fg
            )
            blocks.append(Text(item.title, style=Style(color=title_col, bold=True)))

            if item.code is not None:
                blocks.append(
                    Syntax(
                        item.code,
                        item.code_lang or "text",
                        theme="monokai",
                        line_numbers=(item.code_lang not in ("bash", "powershell")),
                        word_wrap=True,
                        background_color=theme.panel_bg,
                    )
                )
                if item.body:
                    blocks.append(Text(f"{item.body}\n", style=Style(color=theme.muted_fg)))
                else:
                    blocks.append(Text(""))
            elif item.diff_before is not None or item.diff_after is not None:
                diff_txt = Text()
                for line in (item.diff_before or "").splitlines()[:20]:
                    diff_txt.append(f"- {line}\n", style=Style(color=theme.danger_fg))
                for line in (item.diff_after or "").splitlines()[:20]:
                    diff_txt.append(f"+ {line}\n", style=Style(color=theme.success_fg))
                blocks.append(diff_txt)
            elif item.kind == "assistant" and "```" in item.body:
                blocks.extend(_render_markdown_with_code(item.body, theme.fg, theme.panel_bg))
            else:
                blocks.append(Text(f"{item.body}\n", style=Style(color=theme.fg)))

        if snap.streaming_text:
            live_txt = Text()
            live_txt.append(
                f"{snap.current_model} (streaming...)\n",
                style=Style(color=theme.slap_fg, bold=True),
            )
            live_txt.append(f"{snap.streaming_text}\n", style=Style(color=theme.fg))
            blocks.append(live_txt)

        feed_content.update(Group(*blocks))

        if scroll_if_sticky and self.sticky_bottom:
            self.call_after_refresh(lambda: feed_scroll.scroll_end(animate=False))

    def _render_diff(self, snap: HarnessUiSnapshot) -> None:
        box = self.query_one("#diff_box", Static)
        diff = snap.latest_diff
        if diff is None:
            box.styles.display = "none"
            return

        theme = snap.theme
        box.styles.display = "block"
        box.styles.background = theme.panel_bg
        box.styles.border = ("solid", theme.muted_fg)
        box.border_title = f" LAST EDIT: {diff.file_path} "

        t = Text()
        if diff.before:
            t.append(f"- {diff.before[:120]}\n", style=Style(color=theme.danger_fg))
        if diff.after:
            t.append(f"+ {diff.after[:120]}", style=Style(color=theme.success_fg))
        box.update(t)

    def _render_decision_card(self, snap: HarnessUiSnapshot) -> None:
        box = self.query_one("#decision_box", Static)
        card = snap.pending_permission
        if card is None:
            box.styles.display = "none"
            return

        theme = snap.theme
        box.styles.display = "block"
        box.styles.background = theme.panel_bg
        box.styles.border = ("double", theme.danger_fg)
        box.border_title = " HUMAN-IN-THE-LOOP DECISION CARD "

        t = Text()
        t.append(
            f"Tool {card.tool_name} requires explicit approval:\n",
            style=Style(color=theme.fg, bold=True),
        )
        t.append(f"{card.summary}\n", style=Style(color=theme.slap_fg))
        t.append(
            "Press [Y] Approve Once | [A] Always in Session | [N] Reject (Triggers Halt)",
            style=Style(color=theme.accent_fg, bold=True),
        )
        box.update(t)

    def _render_prompt_box(self, snap: HarnessUiSnapshot) -> None:
        inp = self.query_one("#prompt_input", Input)
        theme = snap.theme
        inp.styles.background = theme.panel_bg
        inp.styles.color = theme.fg
        inp.styles.border = (
            theme.border_style,
            theme.slap_fg if snap.is_busy else theme.accent_fg,
        )
        inp.border_title = (
            " AGENT RUNNING (Press ESC to HALT) "
            if snap.is_busy
            else " PROMPT, !<cmd> OR /COMMAND (/slap /reset /mode /run /mascot /themes /halt) "
        )


async def launch_slapcrt_tui(client: HarnessClient) -> None:
    app = SlapCrtApp(client)
    await app.run_async()
