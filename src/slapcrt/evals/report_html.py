"""
Module `slapcrt.evals.report_html` — self-contained interactive HTML evaluation dashboard.

Generates a single offline-ready HTML file (zero external CDN dependencies) featuring:
- KPI cards (Pass Rate, Total Cost, A/B Cost Savings %, Cache Hit Rate, Regressions),
- Visual bar charts comparing A/B costs (`Slap Ladder` vs `Frontier-Only`) and per-model spend,
- Baseline regression diff table (when `--baseline` is provided),
- Expandable JSONL Event Sourcing Replay timeline for every single task!
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .regression import RegressionReport
from .runner import ABComparisonReport, EvalRunReport


def generate_html_report(
    report: EvalRunReport,
    output_path: str | Path,
    ab_report: ABComparisonReport | None = None,
    regression_report: RegressionReport | None = None,
) -> Path:
    """Writes a self-contained dark-mode interactive HTML eval dashboard to `output_path`."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    savings_card = ""
    ab_section = ""
    if ab_report is not None:
        savings_card = f"""
        <div class="kpi kpi-accent">
          <div class="kpi-label">A/B Cost Savings</div>
          <div class="kpi-value">{ab_report.cost_savings_pct:.1f}%</div>
          <div class="kpi-sub">-${ab_report.cost_savings_usd:.6f} vs frontier-only</div>
        </div>
        """
        max_cost = max(ab_report.ladder.total_cost_usd, ab_report.frontier.total_cost_usd, 1e-9)
        ladder_w = max(4.0, (ab_report.ladder.total_cost_usd / max_cost) * 100.0)
        frontier_w = max(4.0, (ab_report.frontier.total_cost_usd / max_cost) * 100.0)
        ab_section = f"""
        <section class="card">
          <h2>A/B Cost Arbitrage: Slap Ladder (L0&rarr;L3) vs Frontier-Only</h2>
          <div class="bar-row">
            <div class="bar-label">Slap Ladder (L0&rarr;L3) &mdash; {ab_report.ladder.pass_rate:.1f}% pass</div>
            <div class="bar-track"><div class="bar-fill bar-ladder" style="width:{ladder_w:.1f}%"></div></div>
            <div class="bar-val">${ab_report.ladder.total_cost_usd:.6f}</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">Frontier-Only &mdash; {ab_report.frontier.pass_rate:.1f}% pass</div>
            <div class="bar-track"><div class="bar-fill bar-frontier" style="width:{frontier_w:.1f}%"></div></div>
            <div class="bar-val">${ab_report.frontier.total_cost_usd:.6f}</div>
          </div>
        </section>
        """

    reg_card = ""
    reg_section = ""
    if regression_report is not None:
        reg_cls = "kpi-danger" if regression_report.has_regressions else "kpi-ok"
        reg_card = f"""
        <div class="kpi {reg_cls}">
          <div class="kpi-label">Regressions vs {html.escape(regression_report.baseline_name)}</div>
          <div class="kpi-value">{regression_report.regression_count}</div>
          <div class="kpi-sub">Fixed: {regression_report.fixed_count} | Cost Spikes: {regression_report.cost_spike_count}</div>
        </div>
        """
        reg_rows = []
        for d in regression_report.diffs:
            bc = f"${d.baseline_cost_usd:.6f}" if d.baseline_cost_usd is not None else "-"
            reg_rows.append(
                f"<tr><td><code>{html.escape(d.task_id)}</code></td>"
                f"<td><span class='badge badge-{d.status.lower()}'>{html.escape(d.status)}</span></td>"
                f"<td>{bc}</td><td>${d.current_cost_usd:.6f}</td>"
                f"<td>{html.escape(d.details)}</td></tr>"
            )
        reg_section = f"""
        <section class="card">
          <h2>Baseline Regression Diff ({html.escape(regression_report.baseline_name)})</h2>
          <table>
            <thead><tr><th>Task</th><th>Status</th><th>Baseline USD</th><th>Current USD</th><th>Details</th></tr></thead>
            <tbody>{"".join(reg_rows)}</tbody>
          </table>
        </section>
        """

    # Model cost attribution rows
    model_rows = []
    for m in report.aggregate_by_model().values():
        model_rows.append(
            f"<tr><td><code>{html.escape(str(m['model']))}</code></td>"
            f"<td>{m['turns']}</td><td>{m['tokens_in']}</td><td>{m['tokens_out']}</td>"
            f"<td>{m['cache_read_tokens']}</td><td>${float(m['cost_usd']):.6f}</td></tr>"
        )

    # Task rows + expandable JSONL event timeline
    task_blocks = []
    for r in report.results:
        t = r.telemetry
        badge = "<span class='badge badge-pass'>PASS</span>" if r.passed else "<span class='badge badge-fail'>FAIL</span>"
        models = html.escape(" -> ".join(dict.fromkeys(t.model_sequence)) or "-")
        ev_items = []
        for idx, ev in enumerate(r.events, start=1):
            ev_items.append(_format_event_row(idx, ev))
        fail_note = f"<div class='fail-note'>{html.escape(r.failure_reason)}</div>" if r.failure_reason else ""
        task_blocks.append(
            f"""
            <details class="task-item">
              <summary>
                <span class="task-left">{badge} <strong>{html.escape(r.task_id)}</strong> <span class="muted">({html.escape(r.category)}) &mdash; {html.escape(r.title)}</span></span>
                <span class="task-right">Turns: {t.turns} | Slaps: {len(t.escalations)} | Tokens: {t.tokens_in}/{t.tokens_out} | <strong>${t.cost_usd:.6f}</strong></span>
              </summary>
              <div class="task-body">
                {fail_note}
                <div class="meta-line"><strong>Models:</strong> <code>{models}</code> &nbsp;|&nbsp; <strong>Cache Hit:</strong> {t.cache_hit_rate:.1f}% &nbsp;|&nbsp; <strong>JSONL Events:</strong> {t.total_events}</div>
                <table class="timeline">
                  <thead><tr><th>#</th><th>Turn</th><th>Type</th><th>Payload</th></tr></thead>
                  <tbody>{"".join(ev_items)}</tbody>
                </table>
              </div>
            </details>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SlapCRT Eval Report &mdash; {html.escape(report.run_id)}</title>
<style>
  :root {{
    --bg: #0d0d11; --panel: #16161e; --border: #2a2a38; --fg: #f2e9e4;
    --muted: #8d869c; --accent: #ff3b6b; --slap: #ffb703; --ok: #2ec4b6; --danger: #ff1654;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--fg); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 22px; color: var(--accent); }}
  h1 span {{ color: var(--slap); }}
  h2 {{ margin: 0 0 12px 0; font-size: 15px; color: var(--slap); text-transform: uppercase; letter-spacing: 0.05em; }}
  .muted {{ color: var(--muted); }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
  .kpi-accent {{ border-color: var(--slap); }}
  .kpi-ok {{ border-color: var(--ok); }}
  .kpi-danger {{ border-color: var(--danger); }}
  .kpi-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; margin: 4px 0; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
  .bar-row {{ display: grid; grid-template-columns: 290px 1fr 110px; gap: 12px; align-items: center; margin: 10px 0; }}
  .bar-track {{ background: #222230; height: 18px; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; }}
  .bar-ladder {{ background: linear-gradient(90deg, var(--ok), var(--slap)); }}
  .bar-frontier {{ background: var(--accent); }}
  .bar-val {{ text-align: right; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .badge-pass, .badge-fixed {{ background: rgba(46,196,182,0.18); color: var(--ok); }}
  .badge-fail, .badge-regression {{ background: rgba(255,22,84,0.2); color: var(--danger); }}
  .badge-cost_spike {{ background: rgba(255,183,3,0.2); color: var(--slap); }}
  .badge-stable, .badge-new {{ background: rgba(141,134,156,0.18); color: var(--muted); }}
  details.task-item {{ background: #12121a; border: 1px solid var(--border); border-radius: 6px; margin-bottom: 10px; }}
  details.task-item summary {{ cursor: pointer; padding: 12px 14px; display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; list-style: none; }}
  details.task-item summary:hover {{ background: #1a1a25; }}
  .task-body {{ padding: 12px 14px; border-top: 1px solid var(--border); }}
  .meta-line {{ font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
  .fail-note {{ background: rgba(255,22,84,0.15); border-left: 3px solid var(--danger); padding: 8px 10px; margin-bottom: 10px; color: #ff8fa3; }}
  .timeline td {{ font-size: 12px; }}
  code {{ color: #d8dee9; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SLAP<span>CRT</span> // EVAL &amp; OBSERVABILITY REPORT</h1>
    <div class="muted">Run: <code>{html.escape(report.run_id)}</code> &middot; Mode: {html.escape(report.mode)} &middot; Strategy: {html.escape(report.strategy)}</div>
  </header>

  <div class="kpis">
    <div class="kpi {'kpi-ok' if report.pass_rate == 100 else 'kpi-danger'}">
      <div class="kpi-label">Pass Rate</div>
      <div class="kpi-value">{report.pass_rate:.1f}%</div>
      <div class="kpi-sub">{report.passed_tasks} / {report.total_tasks} tasks passed</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Total Cost</div>
      <div class="kpi-value">${report.total_cost_usd:.6f}</div>
      <div class="kpi-sub">{report.total_tokens_in:,} in / {report.total_tokens_out:,} out</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Cache Hit Rate</div>
      <div class="kpi-value">{report.cache_hit_rate:.1f}%</div>
      <div class="kpi-sub">{report.total_cache_read:,} cached input tokens</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Turns &amp; Slaps</div>
      <div class="kpi-value">{report.total_turns} / {report.total_escalations}</div>
      <div class="kpi-sub">Wall time: {report.total_duration_ms}ms</div>
    </div>
    {savings_card}
    {reg_card}
  </div>

  {ab_section}
  {reg_section}

  <section class="card">
    <h2>Cost Attribution by Model</h2>
    <table>
      <thead><tr><th>Model</th><th>Turns</th><th>Tokens In</th><th>Tokens Out</th><th>Cache Read</th><th>Cost USD</th></tr></thead>
      <tbody>{"".join(model_rows)}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>Task Trajectories &amp; JSONL Event Replay (Click a Task to Inspect)</h2>
    {"".join(task_blocks)}
  </section>
</div>
</body>
</html>
"""
    target.write_text(page, encoding="utf-8")
    return target


def _format_event_row(idx: int, ev: dict[str, Any]) -> str:
    etype = str(ev.get("type", "unknown"))
    turn = html.escape(str(ev.get("turn", "-")))
    if etype == "state_change":
        summary = f"{ev.get('from')} -> {ev.get('to')}"
    elif etype == "user_message":
        summary = str(ev.get("text", ""))[:180]
    elif etype == "model_stream":
        summary = (
            f"model={ev.get('model')} in={ev.get('tokensIn')} out={ev.get('tokensOut')} "
            f"cache={ev.get('cacheReadTokens', 0)} cost=${float(ev.get('costUsd', 0.0)):.6f} "
            f"lat={ev.get('latencyMs', 0)}ms"
        )
    elif etype == "tool_use":
        summary = f"{ev.get('tool')} {json.dumps(ev.get('input', {}))[:160]}"
    elif etype == "tool_result":
        tag = "ERROR" if ev.get("isError") else "OK"
        summary = f"{ev.get('tool')} [{tag}, {ev.get('durationMs', 0)}ms] {str(ev.get('output', ''))[:140]}"
    elif etype == "validation":
        summary = f"[{ev.get('gate')}] {str(ev.get('verdict', '')).upper()} — {ev.get('details') or 'ok'}"
    elif etype == "escalation":
        summary = f"L{ev.get('level')} ({ev.get('from')} -> {ev.get('to')}) {str(ev.get('trigger', ''))[:140]}"
    elif etype == "context_compacted":
        summary = (
            f"tokens {ev.get('tokensBefore', 0)} -> {ev.get('tokensAfter', 0)} "
            f"(saved {ev.get('savedTokens', 0)})"
        )
    elif etype == "circuit_breaker":
        summary = f"HALT ({ev.get('reason')}): {ev.get('details') or ''}"
    else:
        summary = json.dumps(ev)[:160]
    return f"<tr><td>{idx}</td><td>{turn}</td><td><code>{html.escape(etype)}</code></td><td>{html.escape(summary)}</td></tr>"
