"""Deterministic confidence and truthful lifecycle reporting regressions."""

import pytest
from scripts.bitnet_planning import _candidate_eligibility
from scripts.run_bitnet import _planner_lines

from bananamilkshakes.runtime.execution_planner import (
    choose_candidate,
    latency_estimate,
)


def record(backend, samples, **flags):
    return {
        "status": "completed",
        "candidate": {"backend": backend},
        "measurement": {"warm_samples_seconds": samples},
        **flags,
    }


@pytest.mark.parametrize(
    "samples", [[True] * 5, [1, 1, 1, 1], [float("nan")] * 5, [0] * 5, [1, 2, 3, 4, 5]]
)
def test_insufficient_invalid_or_unstable_timings_are_rejected(samples):
    assert latency_estimate({"warm_samples_seconds": samples}) is None


def test_reference_variability_cannot_manufacture_improvement():
    # Baseline upper estimate is 1.18, but lower estimate is only .82.
    winner, _ = choose_candidate(
        [
            record("reference", [0.91, 0.91, 1, 1.09, 1.09]),
            record("packed-scalar", [0.9] * 5),
        ]
    )
    assert winner is None


def test_explicit_ineligibility_is_authoritative_even_with_fast_samples():
    winner, _ = choose_candidate(
        [
            record("reference", [1] * 5),
            record("experimental", [0.01] * 5, numerically_qualified=False),
        ]
    )
    assert winner is None


def test_scoring_is_order_independent_for_tied_candidates():
    records = [record("reference", [2] * 5), record("b", [1] * 5), record("a", [1] * 5)]
    assert choose_candidate(records)[0]["candidate"] == {"backend": "a"}
    assert choose_candidate(list(reversed(records)))[0]["candidate"] == {"backend": "a"}


def test_eligibility_metadata_does_not_break_configuration_comparison():
    cpu = {"logical_processors_available": [0]}
    config = {
        "backend": "packed-scalar",
        "native_threads": 1,
        "torch_threads": 1,
        "torch_interop_threads": 1,
    }
    evaluations = {
        phase: [{"configuration": config, "status": "measured"}]
        for phase in ("prefill", "decode")
    }
    for evaluation in (evaluations, {}):
        found = next(
            item
            for item in _candidate_eligibility(cpu, evaluation, config)
            if item["backend"] == "packed-scalar"
        )
        assert found["performance_measured"]
        assert found["eligible_for_selection"]
        assert found["selected_for_execution"]


def test_plan_reporting_distinguishes_new_reused_and_insufficient():
    assert _planner_lines({"status": "optimized"}) == [
        "[Planner] Execution plan optimized.",
        "[Planner] Selected None (native=None, torch=None).",
    ]
    assert _planner_lines({"status": "optimized", "compatible_plans_reused": 4}) == [
        "[Planner] Optimized execution plan loaded.",
        "[Planner] Selected None (native=None, torch=None).",
    ]
    assert _planner_lines({"status": "runtime_rejected"}) == [
        "[Planner] Saved configuration rejected by runtime. Using existing backend."
    ]
    assert _planner_lines({"status": "insufficient"}) == [
        "[Planner] Insufficient measurements. Using existing backend."
    ]
