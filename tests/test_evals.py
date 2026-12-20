"""Tests for `slapcrt.evals` — Event Sourcing replay, telemetry, A/B benchmarking, regressions, capture & HTML report."""

from __future__ import annotations

from pathlib import Path

import pytest

from slapcrt.evals import (
    EvalRunner,
    EvalStore,
    RegressionDetector,
    TrajectoryAnalyzer,
    capture_session_to_task,
    generate_html_report,
    load_captured_tasks,
)


@pytest.mark.asyncio
async def test_ab_eval_suite_cost_arbitrage_and_html_report(tmp_path: Path) -> None:
    eval_dir = tmp_path / "evals"
    runner = EvalRunner(output_dir=eval_dir, mock_mode=True)

    ab = await runner.run_ab_benchmark()
    assert ab.ladder.total_tasks == 8
    assert ab.ladder.passed_tasks == 8
    assert ab.ladder.pass_rate == 100.0
    assert ab.frontier.passed_tasks == 8

    # Slap Ladder (L0 -> L3 -> L0) must be significantly cheaper than Frontier-Only
    assert ab.ladder.total_cost_usd < ab.frontier.total_cost_usd
    assert ab.cost_savings_pct > 50.0
    assert ab.ladder.total_escalations > 0
    assert ab.ladder.cache_hit_rate > 0.0

    # Verify JSONL Event Sourcing replay on one of the escalated tasks
    bugfix_res = next(r for r in ab.ladder.results if r.task_id == "bugfix_arithmetic")
    replayed_tel, replayed_events = TrajectoryAnalyzer.from_jsonl_file(bugfix_res.event_log_path)
    assert replayed_tel.final_state == "COMPLETED"
    assert replayed_tel.max_escalation_level == 3
    assert "eval-haiku-cheap" in replayed_tel.by_model
    assert "eval-opus-frontier" in replayed_tel.by_model
    assert len(replayed_events) == replayed_tel.total_events

    # Verify HTML dashboard export
    html_out = generate_html_report(ab.ladder, eval_dir / "report.html", ab_report=ab)
    content = html_out.read_text(encoding="utf-8")
    assert "SLAP<span>CRT</span>" in content
    assert "A/B Cost Arbitrage" in content
    assert "bugfix_arithmetic" in content


@pytest.mark.asyncio
async def test_eval_store_regression_detector_and_session_capture(tmp_path: Path) -> None:
    eval_dir = tmp_path / "evals"
    runner = EvalRunner(output_dir=eval_dir, mock_mode=True)
    store = EvalStore(eval_dir)
    try:
        baseline_report = await runner.run_suite(strategy="ladder")
        summary_json = store.save_run(baseline_report, baseline_name="main")
        assert summary_json.exists()
        assert len(store.list_runs()) == 1

        loaded_baseline = store.get_baseline("main")
        assert loaded_baseline is not None

        # Simulate a regression (PASS -> FAIL) and a cost spike (+100%) on a fresh run
        current_report = await runner.run_suite(strategy="ladder")
        current_report.results[0].passed = False
        current_report.results[0].failure_reason = "Simulated test failure"
        current_report.results[1].telemetry.cost_usd = (
            current_report.results[1].telemetry.cost_usd * 2.5
        )

        reg = RegressionDetector(cost_spike_threshold_pct=25.0).compare(
            "main", loaded_baseline, current_report
        )
        assert reg.has_regressions is True
        assert reg.regression_count == 1
        assert reg.cost_spike_count == 1

        # Verify turning a recorded JSONL session into a captured regression task
        sample_jsonl = current_report.results[0].event_log_path
        captured_path = capture_session_to_task(
            sample_jsonl, eval_dir / "captured_tasks", task_id="captured_bug_1"
        )
        assert captured_path.exists()
        captured_tasks = load_captured_tasks(eval_dir / "captured_tasks")
        assert len(captured_tasks) == 1
        assert captured_tasks[0].id == "captured_bug_1"
    finally:
        store.close()
