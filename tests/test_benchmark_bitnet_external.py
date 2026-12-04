"""Tests for the external comparator's deterministic worker and report helpers."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import benchmark_bitnet_external as harness
import pytest


def test_llama_command_pins_greedy_cpu_threads_context_and_bf16_cache():
    command = harness.build_llama_command(
        "llama-cli",
        "model.gguf",
        "User: hello<|eot_id|>Assistant: ",
        generated_tokens=16,
        threads=4,
    )
    assert command[command.index("--threads") + 1] == "4"
    assert command[command.index("--threads-batch") + 1] == "4"
    assert command[command.index("--ctx-size") + 1] == "4096"
    assert command[command.index("--temp") + 1] == "0.0"
    assert command[command.index("--cache-type-k") + 1] == "bf16"
    assert command[command.index("--cache-type-v") + 1] == "bf16"
    assert "--no-conversation" in command
    assert "--simple-io" in command
    assert "--no-warmup" in command
    assert command[command.index("--prompt") + 1].startswith("User: ")
    with pytest.raises(ValueError, match="positive"):
        harness.build_llama_command(
            "llama-cli", "model.gguf", "x", generated_tokens=0, threads=4
        )


def test_token_id_parser_and_identical_prompt_preflight(monkeypatch):
    assert harness.parse_token_ids("[128000, 15, 128009]\n") == [128000, 15, 128009]
    with pytest.raises(ValueError, match="token-ID"):
        harness.parse_token_ids("no tokens here")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="[128000, 15, 128009]\n", stderr="")

    monkeypatch.setattr(harness.subprocess, "run", fake_run)
    actual = harness.verify_prompt_tokens(
        "llama-tokenize", "model.gguf", "User: x", [128000, 15, 128009], 10
    )
    assert actual == [128000, 15, 128009]
    assert "--ids" in calls[0][0] and "--log-disable" in calls[0][0]
    assert calls[0][1]["timeout"] == 10


def test_token_preflight_rejects_vocab_or_bos_mismatch(monkeypatch):
    monkeypatch.setattr(
        harness.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="[15, 16]", stderr=""
        ),
    )
    with pytest.raises(ValueError, match="token IDs differ"):
        harness.verify_prompt_tokens("tok", "model", "prompt", [128000, 15, 16], 1)


def test_llama_timing_parser_preserves_missing_metrics_and_actual_token_counts():
    stderr = """llama_print_timings: load time = 250.00 ms
llama_print_timings: prompt eval time = 100.00 ms / 32 tokens
llama_print_timings: eval time = 300.00 ms / 15 runs
llama_print_timings: total time = 410.00 ms / 47 tokens
system_info: n_threads = 4 / 8 | CPU : AVX2 = 1 | AVX512 = 1 |
"""
    parsed = harness.parse_llama_metrics("hello", stderr, 1.2)
    assert parsed["status"] == "completed"
    assert parsed["actual_prompt_tokens"] == 32
    assert parsed["actual_generated_tokens"] == 16
    assert parsed["decode_forward_passes"] == 15
    assert parsed["prefill_tokens_per_second"] == pytest.approx(320)
    assert parsed["decode_tokens_per_second"] == pytest.approx(50)
    assert parsed["model_loading_seconds"] == pytest.approx(0.25)
    assert "AVX2 = 1" in parsed["upstream_runtime_system_info"]
    assert parsed["subprocess_wall_seconds"] == 1.2
    incomplete = harness.parse_llama_metrics("", "load time = 1.0 ms", 0.0)
    assert incomplete["status"] == "metrics_missing"
    assert incomplete["actual_prompt_tokens"] is None
    assert incomplete["actual_generated_tokens"] is None
    assert incomplete["decode_tokens_per_second"] is None


def test_external_case_identity_and_prompt_fingerprint_omit_prompt_text():
    detail = harness._case_detail(
        "bitnet.cpp-i2_s",
        32,
        [128000, 10, 128009],
        [10, 128009],
        16,
        4,
        1,
        False,
    )
    assert detail["backend"] == "bitnet.cpp-i2_s"
    assert detail["actual_prompt_tokens"] == 3
    assert detail["prompt_token_ids_sha256"]
    assert detail["prompt_token_sequences_equal"] is False
    assert detail["prompt_token_sequence_difference"] == "upstream_only_leading_bos"
    assert "prompt" not in detail


def test_adaptive_worker_reports_fallback_instead_of_claiming_optimization(monkeypatch):
    result = {
        "returncode": 0,
        "stdout": json.dumps(
            {
                "generated_text": "output",
                "generated_token_ids": [20, 21],
                "statistics": {
                    "adaptive_execution": {
                        "status": "insufficient",
                        "decision_reason": "missing_measurements",
                        "coverage": {"completed": 7, "required": 8},
                    },
                    "selected_backend": "reference",
                    "native_worker_count": 1,
                    "native_worker_pool_size_configured": 1,
                    "pytorch_thread_count": 1,
                    "pytorch_interop_thread_count": 1,
                    "prompt_tokens": 32,
                    "generated_tokens": 2,
                },
            }
        ),
        "stderr": "",
        "wall_seconds": 1.0,
        "first_output_seconds": 0.4,
    }
    monkeypatch.setattr(harness, "_run_capture", lambda *args, **kwargs: result)
    args = SimpleNamespace(
        case_timeout=30,
        prompt_content="prompt",
        model=Path("model"),
        adaptive_profile_dir=Path("profile"),
        cpu_affinity=None,
    )
    case = {
        "backend": "adaptive",
        "generation_tokens": 2,
        "requested_prompt_tokens": 32,
    }
    row = harness._run_engine_worker(args, case)
    assert row["status"] == "adaptive_fallback"
    assert row["selected_backend"] == "reference"
    assert row["adaptive_plan_status"] == "insufficient"
    assert row["adaptive_measurement_coverage"] == {"completed": 7, "required": 8}


def test_adaptive_worker_only_marks_qualified_avx2_plan_optimized(monkeypatch):
    result = {
        "returncode": 0,
        "stdout": json.dumps(
            {
                "generated_text": "output",
                "generated_token_ids": [20],
                "statistics": {
                    "adaptive_execution": {"status": "optimized"},
                    "selected_backend": "packed-avx2-threaded",
                    "native_worker_count": 4,
                    "native_worker_pool_size_configured": 4,
                    "pytorch_thread_count": 2,
                    "pytorch_interop_thread_count": 1,
                },
            }
        ),
        "stderr": "",
        "wall_seconds": 1,
        "first_output_seconds": 0.5,
    }
    monkeypatch.setattr(harness, "_run_capture", lambda *args, **kwargs: result)
    args = SimpleNamespace(
        case_timeout=30,
        prompt_content="prompt",
        model=Path("model"),
        adaptive_profile_dir=Path("profile"),
        cpu_affinity=None,
    )
    row = harness._run_engine_worker(
        args,
        {
            "backend": "adaptive",
            "generation_tokens": 1,
            "requested_prompt_tokens": 32,
        },
    )
    assert row["status"] == "completed"
    assert row["native_workers_observed"] == 4
    assert row["pytorch_threads_effective"] == 2


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (
            {
                "returncode": 2,
                "stderr": "unsupported I2_S kernel",
                "stdout": "",
                "wall_seconds": 0.1,
                "first_output_seconds": None,
                "peak_process_ram_bytes": None,
            },
            "exited 2",
        ),
        (
            {
                "returncode": 0,
                "stderr": "load time = 1ms",
                "stdout": "",
                "wall_seconds": 0.1,
                "first_output_seconds": None,
                "peak_process_ram_bytes": None,
            },
            "timing records",
        ),
    ],
)
def test_external_worker_fails_explicitly_on_nonzero_or_missing_metrics(
    monkeypatch, result, message
):
    monkeypatch.setattr(harness, "_run_capture", lambda *args, **kwargs: result)
    args = SimpleNamespace(
        llama_cli=Path("llama-cli"),
        upstream_model=Path("model.gguf"),
        prompt_rendered="User: hello",
        case_timeout=10,
        context_size=4096,
    )
    with pytest.raises(RuntimeError, match=message):
        harness._run_external_worker(
            args,
            {
                "generation_tokens": 16,
                "threads": 4,
            },
        )


def test_external_worker_classifies_timeout_without_backend_substitution(monkeypatch):
    def timeout(*args, **kwargs):
        raise harness.subprocess.TimeoutExpired(["llama-cli"], timeout=1)

    monkeypatch.setattr(harness, "_run_capture", timeout)
    args = SimpleNamespace(
        llama_cli=Path("llama-cli"),
        upstream_model=Path("model.gguf"),
        prompt_rendered="prompt",
        case_timeout=1,
        context_size=4096,
    )
    with pytest.raises(RuntimeError, match="exceeded 1s"):
        harness._run_external_worker(args, {"generation_tokens": 16, "threads": 4})


def test_resumable_case_persists_completed_sample_and_reuses_on_resume(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic checkpoint identity")
    output = tmp_path / "external.json"
    invocations = []
    detail = {"engine": "fake", "sample": 1}

    def command(report_path):
        code = (
            "import json,sys; "
            "open(sys.argv[1],'w').write(json.dumps({'results':[{'status':'completed',"
            "'actual_prompt_tokens':32,'actual_generated_tokens':4}]}))"
        )
        invocations.append(1)
        return [sys.executable, "-c", code, str(report_path)]

    case = {
        "id": json.dumps(detail, sort_keys=True),
        "detail": detail,
        "command": command,
    }
    configuration = {"model": str(model), "external_sha256": "fake-binary"}
    kwargs = {
        "root": harness.ROOT,
        "entrypoint": Path(harness.__file__),
        "output": output,
        "output_field": "results",
        "cases": [case],
        "configuration": configuration,
        "case_timeout": 10,
        "total_timeout": 30,
    }
    harness.run_resumable_cases(**kwargs)
    first = json.loads(output.read_text())
    assert first["results"][0]["actual_prompt_tokens"] == 32
    assert first["qualification"]["case_status"][case["id"]]["status"] == "completed"
    harness.run_resumable_cases(**(kwargs | {"resume": True}))
    assert len(invocations) == 1


def test_resumable_cases_persist_budget_exhaustion_for_later_resume(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic checkpoint identity")
    output = tmp_path / "budget.json"
    code = "import time; time.sleep(5)"
    cases = [
        {
            "id": str(index),
            "detail": {"backend": "synthetic", "sample": index},
            "command": lambda _path: [sys.executable, "-c", code],
        }
        for index in range(2)
    ]
    harness.run_resumable_cases(
        root=harness.ROOT,
        entrypoint=Path(harness.__file__),
        output=output,
        output_field="results",
        cases=cases,
        configuration={"model": str(model), "external_sha256": "synthetic"},
        case_timeout=10,
        total_timeout=0.2,
    )
    report = json.loads(output.read_text())
    statuses = [
        entry["status"] for entry in report["qualification"]["case_status"].values()
    ]
    assert statuses == ["budget_exhausted", "incomplete"]
    assert report["qualification"]["total_timeout_seconds"] == 0.2


def test_resumable_cases_classify_worker_timeout_as_resumable(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic checkpoint identity")
    output = tmp_path / "timeout.json"
    case = {
        "id": "timeout",
        "detail": {"backend": "synthetic", "sample": 1},
        "command": lambda _path: [sys.executable, "-c", "raise SystemExit(124)"],
    }
    harness.run_resumable_cases(
        root=harness.ROOT,
        entrypoint=Path(harness.__file__),
        output=output,
        output_field="results",
        cases=[case],
        configuration={"model": str(model), "external_sha256": "synthetic"},
        case_timeout=10,
        total_timeout=30,
    )
    report = json.loads(output.read_text())
    assert report["qualification"]["case_status"]["timeout"]["status"] == "timed_out"


def test_summary_excludes_warmup_and_reports_median_and_mad():
    result = harness._summary(
        {
            "results": [
                {
                    "status": "completed",
                    "engine": "packed-avx2-threaded",
                    "actual_prompt_tokens": 32,
                    "threads": 4,
                    "warmup": True,
                    "total_generation_seconds": 99,
                },
                {
                    "status": "completed",
                    "engine": "packed-avx2-threaded",
                    "actual_prompt_tokens": 32,
                    "threads": 4,
                    "warmup": False,
                    "total_generation_seconds": 1.0,
                },
                {
                    "status": "completed",
                    "engine": "packed-avx2-threaded",
                    "actual_prompt_tokens": 32,
                    "threads": 4,
                    "warmup": False,
                    "total_generation_seconds": 1.2,
                },
            ]
        }
    )
    row = result["packed-avx2-threaded:32:native4"]
    assert row["completed_samples"] == 2
    assert row["attempted_samples"] == 2
    assert row["median_inference_seconds"] == pytest.approx(1.1)
    assert row["mad_seconds"] == pytest.approx(0.1)


def test_summary_does_not_call_adaptive_fallback_a_measured_optimization():
    summary = harness._summary(
        {
            "results": [
                {
                    "engine": "adaptive",
                    "actual_prompt_tokens": 32,
                    "status": "adaptive_fallback",
                    "total_generation_seconds": 1.5,
                }
            ]
        }
    )
    assert summary["adaptive:32:nativejoint"]["completed_samples"] == 0
    assert summary["adaptive:32:nativejoint"]["fallback_samples"] == 1
    assert summary["adaptive:32:nativejoint"]["median_inference_seconds"] is None
    assert not summary["adaptive:32:nativejoint"]["adaptive_optimized"]


def test_summary_groups_requested_prompt_and_reports_phase_metrics():
    summary = harness._summary(
        {
            "results": [
                {
                    "engine": engine,
                    "requested_prompt_tokens": 32,
                    "actual_prompt_tokens": actual,
                    "engine_prompt_token_count": 31,
                    "actual_generated_tokens": 16,
                    "threads": 4,
                    "status": "completed",
                    "warmup": False,
                    "total_generation_seconds": 2.0,
                    "prefill_tokens_per_second": 10.0,
                    "decode_tokens_per_second": 8.0,
                    "model_loading_seconds": 0.5,
                }
                for engine, actual in (
                    ("packed-avx2-threaded", 31),
                    ("bitnet.cpp-i2_s", 32),
                )
            ]
        }
    )
    engine = summary["packed-avx2-threaded:32:native4"]
    external = summary["bitnet.cpp-i2_s:32:native4"]
    assert engine["actual_prompt_token_counts"] == [31]
    assert external["actual_prompt_token_counts"] == [32]
    assert engine["actual_generated_token_counts"] == [16]
    assert engine["median_prefill_tokens_per_second"] == 10
    assert external["median_decode_tokens_per_second"] == 8
    assert engine["median_model_loading_seconds"] == 0.5


def test_rebuild_summary_updates_saved_report_without_starting_cases(tmp_path, capsys):
    output = tmp_path / "report.json"
    output.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "engine": "adaptive",
                        "requested_prompt_tokens": 32,
                        "actual_prompt_tokens": 31,
                        "native_workers_observed": 4,
                        "status": "completed",
                        "warmup": False,
                        "total_generation_seconds": 2.5,
                    }
                ]
            }
        )
    )
    assert harness.main(["--output", str(output), "--rebuild-summary", "--json"]) == 0
    report = json.loads(output.read_text())
    assert (
        report["comparison_summary"]["adaptive:32:native4"]["median_inference_seconds"]
        == 2.5
    )
    assert (
        json.loads(capsys.readouterr().out)["adaptive:32:native4"][
            "median_inference_seconds"
        ]
        == 2.5
    )


def test_summary_keeps_native_thread_counts_separate():
    result = harness._summary(
        {
            "results": [
                {
                    "engine": "bitnet.cpp-i2_s",
                    "actual_prompt_tokens": 32,
                    "threads": threads,
                    "status": "completed",
                    "warmup": False,
                    "llama_total_timing_seconds": 1 / threads,
                }
                for threads in (4, 8)
            ]
        }
    )
    assert result["bitnet.cpp-i2_s:32:native4"]["completed_samples"] == 1
    assert result["bitnet.cpp-i2_s:32:native8"]["completed_samples"] == 1


def test_output_text_comparison_pairs_same_prompt_and_sample():
    report = {
        "results": [
            {
                "engine": "packed-avx2-threaded",
                "threads": 4,
                "prompt_token_ids_sha256": "prompt-a",
                "sample": 1,
                "status": "completed",
                "generated_text": "same",
                "generated_token_ids": [10, 11],
            },
            {
                "engine": "bitnet.cpp-i2_s",
                "threads": 4,
                "prompt_token_ids_sha256": "prompt-a",
                "sample": 1,
                "status": "completed",
                "generated_text": "same",
                "generated_token_ids": [10, 11],
            },
            {
                "engine": "adaptive",
                "prompt_token_ids_sha256": "prompt-b",
                "sample": 1,
                "status": "completed",
                "generated_text": "different prompt",
            },
        ]
    }
    harness._annotate_text_comparisons(report)
    assert report["results"][1]["generated_token_ids_match_packed_avx2_4thread"] is True
    assert report["results"][1]["greedy_text_matches_packed_avx2_4thread"] is True
    assert "greedy_text_matches_packed_avx2_4thread" not in report["results"][2]
