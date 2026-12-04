import argparse
import json
import sys

import pytest
from scripts.run_bitnet import _write_stats

from bananamilkshakes.runtime.cli_reporting import (
    add_output_mode_arguments,
    emit,
    hardware_summary_lines,
    inference_summary,
    profile_run_lines,
)


def test_default_report_is_concise_and_separate_from_generated_text(capsys):
    sys.stdout.write("Generated answer")
    emit({"secret_fingerprint": "abc"}, lines=["[Hardware] Compatible profile loaded."])
    captured = capsys.readouterr()
    assert captured.out == "Generated answer"
    assert captured.err == "[Hardware] Compatible profile loaded.\n"
    assert "secret_fingerprint" not in captured.err


def test_debug_has_full_diagnostics_on_stderr(capsys):
    emit({"hardware_fingerprint": "abc"}, mode="debug", lines=["ignored"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err) == {"hardware_fingerprint": "abc"}


def test_json_is_structured_stdout_without_prefixes(capsys):
    emit({"generated_text": "hello", "statistics": {"tokens": 2}}, mode="json")
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == {
        "generated_text": "hello",
        "statistics": {"tokens": 2},
    }


def test_stats_json_export_remains_available(tmp_path):
    output = tmp_path / "stats.json"
    _write_stats({"tokens": 3}, output)
    assert json.loads(output.read_text()) == {"tokens": 3}


def test_inference_summary_reports_opt_in_shared_quantization_only_when_enabled():
    stats = {"generated_tokens": 4, "total_generation_seconds": 1.5}
    assert inference_summary(stats) == ["[Inference] Generated 4 token(s) in 1.50s."]
    assert inference_summary(stats | {"shared_activation_quantization": True}) == [
        "[Engine] Shared activation quantization enabled.",
        "[Inference] Generated 4 token(s) in 1.50s.",
    ]


def test_debug_and_json_are_mutually_exclusive():
    parser = argparse.ArgumentParser()
    add_output_mode_arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--debug", "--json"])


def test_profile_creation_reuse_partial_invalidation_and_storage_messages():
    created = {
        "status": "miss",
        "hardware_status": "missing",
        "measurement_counts": {"newly_completed": 1},
    }
    assert profile_run_lines(created) == ["[Hardware] Profile created successfully."]
    partial = {
        "status": "miss",
        "hardware_status": "missing",
        "measurement_counts": {"newly_completed": 1, "timed_out": 1},
    }
    assert profile_run_lines(partial) == [
        "[Hardware] Profile saved with incomplete measurements.",
        "[Hardware] 1 completed, 1 timed out.",
    ]
    warm = {
        "status": "hit",
        "measurement_counts": {"reused_completed": 1, "cached_timed_out": 1},
    }
    assert "incomplete measurements" in profile_run_lines(warm)[0]
    assert profile_run_lines(warm)[1] == "[Hardware] 1 completed, 1 cached timeout."
    changed = {
        "status": "miss",
        "invalidated_measurements": {"threaded": ["cpu_environment_fingerprint"]},
        "measurement_counts": {
            "newly_completed": 1,
            "reused_completed": 1,
            "invalidated": 1,
        },
    }
    assert profile_run_lines(changed)[:2] == [
        "[Hardware] CPU affinity or availability changed.",
        "[Hardware] Reused 1 measurement(s); refreshed 1.",
    ]
    unwritable = created | {"persistence_status": "unavailable: read only"}
    assert "storage unavailable" in profile_run_lines(unwritable)[-1]


def test_hardware_summary_uses_discovered_values_and_hides_raw_records():
    report = {
        "status": "hit",
        "compatible": True,
        "current": {
            "cpu": {
                "vendor": "Example",
                "model_name": "Example CPU",
                "physical_cores": 4,
                "physical_cores_available": 3,
                "logical_processors": list(range(8)),
                "logical_processors_available": list(range(6)),
                "caches": [
                    {"level": 2, "type": "unified", "size_bytes": 1024 * 1024},
                    {"level": 2, "type": "unified", "size_bytes": 1024 * 1024},
                ],
            },
            "accelerators": {"status": "not_probed"},
        },
        "kernel_records": {"a": {"status": "completed"}, "b": {"status": "timed_out"}},
    }
    lines = hardware_summary_lines(report)
    assert "CPU: Example CPU" in lines
    assert "Available cores: 3/4" in lines
    assert "L2 cache: 2 × 1 MiB" in lines
    assert "Kernel measurements: 1 completed, 1 timed out" in lines
    assert "Accelerator discovery: Deferred" in lines
