import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from scripts import benchmark_engine as benchmark

from bananamilkshakes.core.foundation_checkpoint import state_fingerprint
from bananamilkshakes.runtime.inference import CacheState


@pytest.mark.parametrize(
    "overrides",
    [
        {"prefill_lengths": (0,)},
        {"prefill_lengths": (97,)},
        {"prefill_lengths": (1, 1)},
        {"prefix_length": 95, "decode_tokens": 2},
        {"prefix_length": 0},
        {"decode_tokens": 0},
        {"iterations": 0},
        {"warmup": -1},
        {"sessions": 0},
        {"mode": "unknown"},
    ],
)
def test_config_validation(overrides):
    benchmark.Config(prefix_length=95, decode_tokens=1).validate(96)
    with pytest.raises(ValueError):
        replace(benchmark.Config(), **overrides).validate(96)


def test_token_inputs_deterministic_and_vocabulary_safe():
    cpu = torch.device("cpu")
    first = benchmark.token_inputs(7, 96, 467, cpu)
    assert torch.equal(first, benchmark.token_inputs(7, 96, 467, cpu))
    assert not torch.equal(first, benchmark.token_inputs(8, 96, 467, cpu))
    assert first.shape == (1, 96) and first.dtype == torch.long
    assert 0 <= first.min() and first.max() < 467


def test_wall_statistics_and_throughput():
    result = benchmark.statistics([4.0, 1.0, 2.0, 3.0], tokens=10)
    assert result == {
        "samples": 4,
        "median_ms": 2.5,
        "mean_ms": 2.5,
        "p95_ms": 4.0,
        "min_ms": 1.0,
        "max_ms": 4.0,
        "stddev_ms": pytest.approx(1.11803398875),
        "tokens_per_second": 4000.0,
    }
    assert benchmark.statistics(range(1, 21))["p95_ms"] == 19


def test_rocm_unavailable_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert benchmark.select_device("cpu") == torch.device("cpu")
    with pytest.raises(SystemExit, match="ROCm GPU unavailable"):
        benchmark.select_device("rocm")
    with pytest.raises(SystemExit, match="NVIDIA CUDA backend unavailable"):
        benchmark.select_device("cuda")


@pytest.mark.parametrize(
    ("hip", "cuda", "requested", "error"),
    [
        (None, "12.8", "cuda", False),
        ("7.2", None, "rocm", False),
        ("7.2", None, "cuda", True),
        (None, "12.8", "rocm", True),
    ],
)
def test_device_selection_checks_actual_torch_backend(
    monkeypatch, hip, cuda, requested, error
):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if error:
        with pytest.raises(SystemExit):
            benchmark.select_device(requested)
    else:
        assert benchmark.select_device(requested) == torch.device("cuda:0")


def test_benchmark_real_cpu_output_cleanup_and_integrity(monkeypatch, tmp_path):
    fixtures = Path(__file__).parent / "fixtures" / "m59_synthetic"
    monkeypatch.setattr(
        benchmark, "BASE", fixtures / "synthetic-foundation.safetensors"
    )
    monkeypatch.setattr(benchmark, "TOKENIZER", fixtures / "synthetic-tokenizer.json")
    monkeypatch.setattr(benchmark, "RESIDUAL", fixtures)
    monkeypatch.setattr(benchmark, "LORA", fixtures)
    monkeypatch.setattr(
        benchmark, "RESIDUAL_CHECKPOINT", fixtures / "synthetic-residual.safetensors"
    )
    monkeypatch.setattr(benchmark, "LORA_MANIFEST", fixtures / "synthetic-lora.json")
    monkeypatch.setattr(benchmark, "OUTPUT_DIR", tmp_path / "benchmark-results")
    sessions, models = [], []
    load, create = benchmark.load_foundation, benchmark.new_session

    def track_model(*args, **kwargs):
        model = load(*args, **kwargs)
        models.append((model, state_fingerprint(model.state_dict())))
        return model

    def track_session(model):
        session = create(model)
        sessions.append(session)
        return session

    monkeypatch.setattr(benchmark, "load_foundation", track_model)
    monkeypatch.setattr(benchmark, "new_session", track_session)
    config = benchmark.Config(
        prefill_lengths=(1, 8),
        prefix_length=4,
        decode_tokens=2,
        warmup=0,
        iterations=1,
        sessions=3,
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        report = benchmark.run(config, torch.device("cpu"))
    finally:
        torch.set_num_threads(threads)

    assert set(report["inference"]) == {"foundation", "residual", "lora"}
    assert report["foundation"]["tensor_bytes"] == 1_717_632
    assert report["foundation"]["weights_unchanged"]
    assert (
        report["foundation"]["checkpoint_sha256"]
        == sha256(benchmark.BASE.read_bytes()).hexdigest()
    )
    assert report["environment"]["device"] == "cpu"
    assert report["timing"]["device"] is None
    assert len(models) == 1 and sessions
    assert all(session.state.cache_state is CacheState.CLOSED for session in sessions)
    model, before = models[0]
    assert state_fingerprint(model.state_dict()) == before
    assert report["inference"]["lora"]["decode_greedy_step"]["wall"]["samples"] == 2
    scale = report["session_scaling"][-1]
    assert scale["shared_foundation_instance"] and scale["session_count"] == 3
    assert scale["memory"]["cache_tensor_bytes_by_session"] == [16128] * 3
    assert report["lifecycle"]["residual_to_lora"]["wall"]["samples"] == 1
    path = tmp_path / "output.json"
    benchmark.write_report(path, report)
    restored = json.loads(path.read_text())
    assert restored["config"]["prefill_lengths"] == [1, 8]
    assert "Output tok/s" in path.with_suffix(".txt").read_text()
    with pytest.raises(FileExistsError):
        benchmark.write_report(path, report)


def test_output_path_cannot_overwrite_reference():
    with pytest.raises(ValueError, match="benchmark-results"):
        benchmark.output_path(benchmark.BASE.with_suffix(".json"))


def test_fingerprint_phases_match_canonical_digest():
    from scripts.execution_diagnostics import fingerprint_phases

    state = {"second": torch.arange(2, dtype=torch.float32), "first": torch.ones(2)}
    config = benchmark.Config(warmup=0, iterations=2)
    timer = benchmark.Timer(torch.device("cpu"))
    expected = state_fingerprint(state)
    result = fingerprint_phases(
        state, timer, lambda t, op: benchmark.sample(t, config, op), expected
    )
    assert result["canonical_sha256"] == expected
    assert result["tensor_count"] == 2 and result["tensor_bytes"] == 16
    assert result["serialized_bytes"] > result["tensor_bytes"]
    assert result["cpu_serialization"]["wall"]["samples"] == 2
    with pytest.raises(RuntimeError, match="canonical digest"):
        fingerprint_phases(
            state, timer, lambda t, op: benchmark.sample(t, config, op), "0" * 64
        )


def test_argmax_validation_probe_samples_both_paths_without_mutating_logits():
    from scripts.execution_diagnostics import validation_after_argmax

    logits = torch.tensor([[[1.0, 2.0, 3.0]]])
    timer = benchmark.Timer(torch.device("cpu"))
    result = validation_after_argmax(
        logits,
        3,
        timer,
        benchmark.Config(warmup=1, iterations=4),
        benchmark.statistics,
    )
    assert result["paired_range_delta"]["host_return"]["samples"] == 4
    assert result["argmax"]["completed_wall"]["samples"] == 4
    assert result["argmax_and_range"]["host_return"]["samples"] == 4
    assert torch.equal(logits, torch.tensor([[[1.0, 2.0, 3.0]]]))


def test_pair_rejects_mismatched_identity_and_source():
    from scripts.qualify_engine_pair import ORDER, qualify

    template = {
        "environment": {
            "device": "cpu",
            "device_name": "cpu",
            "pytorch": "2.14.1",
            "hip": None,
            "cpu_threads": 1,
        },
        "config": {"seed": 19},
        "input_tokens_sha256": "tokens",
        "foundation": {"checkpoint_sha256": "base"},
        "adapters": {"lora": {"checkpoint_sha256": "adapter"}},
    }
    reports = {label: {**template, "engine_source_sha256": label[0]} for label in ORDER}
    assert qualify(reports) == {label: label[0] for label in ORDER}
    with pytest.raises(ValueError, match="configuration"):
        qualify(
            {**reports, "b2": {**reports["b2"], "input_tokens_sha256": "different"}}
        )
    with pytest.raises(ValueError, match="distinct"):
        qualify(
            {
                label: {**report, "engine_source_sha256": "a"}
                for label, report in reports.items()
            }
        )


def test_paired_generation_alternates_and_excludes_warmup():
    from scripts.execution_diagnostics import paired_generation

    order = []
    config = benchmark.Config(warmup=1, iterations=2, decode_tokens=2)
    results = paired_generation(
        lambda: order.append("public"),
        lambda: order.append("generate"),
        benchmark.Timer(torch.device("cpu")),
        config,
        benchmark.statistics,
    )
    assert order == ["public", "generate", "generate", "public", "public", "generate"]
    assert all(result["wall"]["samples"] == 2 for result in results.values())
