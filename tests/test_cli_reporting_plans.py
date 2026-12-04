from bananamilkshakes.runtime.cli_reporting import (
    execution_plan_explanation,
    execution_plan_summary_lines,
)


def test_plan_explanation_filters_and_summarizes_joint_session_decision():
    decision = {
        "status": "optimized",
        "configuration": {
            "backend": "packed-avx2-threaded",
            "native_threads": 4,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        },
        "rationale": "lowest eligible measured common configuration",
        "assumptions": {
            "prompt_rows": 8,
            "prefill_measurement_rows": 8,
            "expected_generation_tokens": 32,
        },
        "coverage": {"completed": 72, "required": 72, "statuses": {"completed": 72}},
        "phase_recommendations": {
            "prefill": {
                "configuration": {
                    "backend": "packed-avx2-threaded",
                    "native_threads": 4,
                    "torch_threads": 1,
                }
            },
            "decode": {
                "configuration": {
                    "backend": "packed-avx2-threaded",
                    "native_threads": 4,
                    "torch_threads": 2,
                }
            },
        },
    }
    plans = {
        "session": {
            "architecture": "fixture-arch",
            "dependencies": {"hardware_fingerprint": "cpu-a"},
            "candidate": {"decision": decision},
        },
        "other": {
            "architecture": "fixture-arch",
            "dependencies": {},
            "candidate": {
                "decision": decision
                | {"assumptions": decision["assumptions"] | {"prompt_rows": 16}}
            },
        },
        "legacy": {"architecture": "fixture-arch", "candidate": {"status": "selected"}},
    }
    report = execution_plan_explanation(
        plans,
        hardware_compatible=True,
        architecture="fixture-arch",
        prompt_rows=8,
        generation_tokens=32,
        current_dependencies={"hardware_fingerprint": "cpu-a"},
    )
    assert report["plan_count"] == 1
    assert report["legacy_phase_plan_count"] == 1
    assert report["plans"][0]["hardware_compatibility"] == "compatible"
    assert report["plans"][0]["backend"] == "packed-avx2-threaded"
    lines = execution_plan_summary_lines(report)
    assert len(lines) <= 14
    assert any("72/72" in line for line in lines)

    detailed = execution_plan_explanation(plans, include_debug=True)
    assert "decision" in detailed["plans"][0]
    assert "dependencies" in detailed["plans"][0]


def test_plan_explanation_distinguishes_stale_and_incomplete_evidence():
    plans = {
        "stale": {
            "architecture": "fixture-arch",
            "dependencies": {"cpu_environment_fingerprint": "affinity-old"},
            "candidate": {
                "decision": {
                    "status": "insufficient",
                    "configuration": None,
                    "rationale": "insufficient_exact_shape_measurements_or_confidence_for_joint_selection",
                    "assumptions": {"prompt_rows": 4, "expected_generation_tokens": 12},
                    "coverage": {"completed": 3, "required": 72},
                }
            },
        }
    }
    report = execution_plan_explanation(
        plans,
        current_dependencies={"cpu_environment_fingerprint": "affinity-new"},
    )
    assert report["plans"][0]["status"] == "stale"
    assert "3/72" in " ".join(execution_plan_summary_lines(report))
