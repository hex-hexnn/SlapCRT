"""Tests for the Textual TUI layer (`SlapCrtApp`, CRT/Octo mascots, 3 headers, `/connect`) and full offline E2E."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from slapcrt.cli.runtime import run_offline_demo_session
from slapcrt.core import (
    AgentRunOutcome,
    BudgetLimits,
    EscalationEngine,
    GateRulesConfig,
    LadderPolicy,
    ModelRouter,
    SessionController,
    SessionUsageTotals,
    ValidationGate,
)
from slapcrt.providers import MockProvider, ModelSpec, ProviderRegistry
from slapcrt.tui import (
    DEFAULT_MASCOT_ID,
    HEADER_VARIANTS,
    MASCOTS,
    ConnectProviderInput,
    ConnectProviderResult,
    HarnessClient,
    SlapCrtApp,
    get_mascot_reaction_label,
    get_theme,
    handle_slash_command,
    pick_next_random_variant,
    render_frame_to_rich_text,
    render_slapcrt_banner,
)


def _make_test_client(
    received_keys: list[str] | None = None,
) -> tuple[HarnessClient, SessionController]:
    reg = ProviderRegistry()
    reg.register(MockProvider("mock-c"))
    reg.register(MockProvider("mock-f"))

    sess = SessionController("sess_tui")
    esc = EscalationEngine(
        LadderPolicy(
            cheap=ModelSpec("mock-c", "cheap-v1"),
            frontier=ModelSpec("mock-f", "frontier-v1"),
        )
    )
    router = ModelRouter(reg, esc)
    gate = ValidationGate(GateRulesConfig(cwd="."))

    async def _run_task(prompt: str, on_delta) -> AgentRunOutcome:
        sess.transition("RUNNING")
        sess.emit({"type": "user_message", "turn": 1, "text": prompt})
        on_delta("Streaming chunk...")
        sess.record_turn_usage(
            1,
            router.current(sess.escalation_level).model,
            "mock-c",
            "Mock reply",
            10,
            5,
            0.0001,
        )
        sess.transition("COMPLETED")
        return AgentRunOutcome("COMPLETED", "Mock reply", 1, SessionUsageTotals(1, 10, 5, 0.0001))

    async def _on_connect(inp: ConnectProviderInput) -> ConnectProviderResult:
        if received_keys is not None and inp.api_key:
            received_keys.append(inp.api_key)
        return ConnectProviderResult(True, "Connected cheaper (Key: ci_l••••••••9999)")

    client = HarnessClient(
        session=sess,
        escalation=esc,
        router=router,
        validation_gate=gate,
        budget_limits=BudgetLimits(max_cost_usd=2.0),
        run_task=_run_task,
        on_connect_provider=_on_connect,
    )
    return client, sess


@pytest.mark.asyncio
async def test_slash_commands_mascots_headers_and_secret_safety() -> None:
    keys: list[str] = []
    client, session = _make_test_client(keys)

    # The default mascot is Retro CRT
    assert DEFAULT_MASCOT_ID == "crt"
    assert client.get_snapshot().mascot.id == "crt"

    # Switching the mascot and the color theme
    await handle_slash_command("/mascot octo", client)
    assert client.get_snapshot().mascot.id == "octo"
    await handle_slash_command("/themes cyber-neon", client)
    assert client.get_snapshot().theme.id == "cyber-neon"

    # Percussive slap up to L3, then stepping back down to the weaker model (L0)
    await handle_slash_command("/slap 3", client)
    assert client.get_snapshot().escalation_level == 3
    assert client.get_snapshot().current_model == "frontier-v1"
    await handle_slash_command("/reset", client)
    assert client.get_snapshot().escalation_level == 0
    assert client.get_snapshot().current_model == "cheap-v1"
    assert client.get_snapshot().last_slap_banner is None
    await handle_slash_command("/slap 3", client)
    await handle_slash_command("/slap 0", client)
    assert client.get_snapshot().escalation_level == 0
    assert client.get_snapshot().current_model == "cheap-v1"

    # Running a command directly from the prompt (`!python ...`)
    await handle_slash_command('!python -c "print(7 * 6)"', client)
    assert "42" in client.get_snapshot().feed[-1].body

    # Validation gates and budget
    await handle_slash_command("/gates json", client)
    assert client.get_validation_gate().get_rules().require_json_output is True
    await handle_slash_command("/budget 12.5", client)
    assert client.get_snapshot().budget_max_usd == 12.5

    # `/connect` safety — the raw key must NOT leak into the EventLog or the feed!
    secret = "ci_live_SUPER_SECRET_KEY_9999"
    await handle_slash_command(
        f"/connect custom https://api.cheaperinference.com/v1 {secret} gpt-4o-mini gpt-4o",
        client,
    )
    assert keys == [secret]
    assert secret not in json.dumps(session.event_log.replay("sess_tui"))
    assert secret not in str(client.get_snapshot().feed)

    # Validate 14x24 pixels for both mascots and the 3 random headers
    theme = get_theme("obsidian-amber")
    for mascot in MASCOTS.values():
        assert len(mascot.slap_strike_frames) == 5
        for frame in [
            *mascot.slap_strike_frames,
            *(f for fl in mascot.state_frames.values() for f in fl),
        ]:
            assert len(frame) == 14
            assert all(len(row) == 24 for row in frame)
        rendered = render_frame_to_rich_text(
            mascot, mascot.slap_strike_frames[2], theme, "ESCALATING", True
        )
        assert len(rendered.plain.splitlines()) == 7

    for v in HEADER_VARIANTS:
        assert pick_next_random_variant(v) == "cyber-slant"
    banner = render_slapcrt_banner("slant", theme.accent_fg, theme.slap_fg)
    assert len(banner.plain.splitlines()) == 5
    assert get_mascot_reaction_label("RUNNING", 2) == "*SLAP!!*"

    # Circuit Breaker safety switch (/halt) at the end
    await handle_slash_command("/halt test stop", client)
    assert session.state == "HALTED"


@pytest.mark.asyncio
async def test_textual_slapcrt_app_headless_ui_and_sticky_scroll() -> None:
    client, _ = _make_test_client()
    app = SlapCrtApp(client, forced_header_variant="cyber-slant")

    async with app.run_test(size=(112, 28)) as pilot:
        # Check that the main UI elements are mounted (RETRO CRT + Session feed)
        mascot_box = app.query_one("#mascot_box")
        feed_scroll = app.query_one("#session_feed")
        assert mascot_box.border_title == " RETRO CRT "
        assert feed_scroll.border_title == " Session feed "
        assert app.sticky_bottom is True

        # Simulate scrolling up -> unpins sticky_bottom
        app.action_scroll_feed_up()
        assert app.sticky_bottom is False

        # Send the /mascot octo command in the Input field -> restores sticky_bottom and changes the mascot!
        await pilot.click("#prompt_input")
        await pilot.press(*"/mascot octo", "enter")
        await pilot.pause(0.1)
        assert app.sticky_bottom is True
        assert mascot_box.border_title == " OCTO-CODER "

        # Test responsiveness and absence of errors when resizing the window (narrow -> wide)
        await pilot.resize_terminal(68, 22)
        await pilot.pause(0.22)
        assert mascot_box.styles.display == "none"

        await pilot.resize_terminal(120, 30)
        await pilot.pause(0.22)
        assert mascot_box.styles.display == "block"


@pytest.mark.asyncio
async def test_offline_e2e_demo_session() -> None:
    res = await run_offline_demo_session()
    outcome = res["outcome"]
    assert outcome.state == "COMPLETED"
    assert res["models_used"] == [
        "mock-haiku-cheap",
        "mock-haiku-cheap",
        "mock-haiku-cheap",
        "mock-opus-frontier",
        "mock-haiku-cheap",
    ]
    assert "escalation" in res["event_types"]
    assert "validation" in res["event_types"]
    assert Path(res["event_log_path"]).exists()
