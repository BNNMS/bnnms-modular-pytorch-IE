"""Bounded, checkpoint-free synthetic planner worker qualification."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from scripts import hardware_profile_worker as worker

from bananamilkshakes.core.bitnet import (
    quantize_activations_fixed,
    unpack_ternary_weights,
)
from bananamilkshakes.core.bitnet_backend import resolve_backend


def test_synthetic_projection_is_deterministic_and_mixed():
    first = worker.synthetic_projection(3, 35, 12)
    second = worker.synthetic_projection(3, 35, 12)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    inputs, packed, scale = first
    weights = unpack_ternary_weights(packed)
    assert weights.unique().tolist() == [-1, 0, 1]
    assert all(row.unique().numel() == 3 for row in weights)
    assert (inputs < 0).any() and (inputs > 0).any() and (inputs == 0).any()
    assert not torch.equal(inputs[0], inputs[1])
    assert not torch.equal(weights[0], weights[1])
    assert scale.tolist() == [1.0]


@pytest.mark.parametrize(
    "name",
    [
        "packed-scalar",
        "packed-avx2-threaded",
        "packed-avx512-threaded",
        "packed-lut-threaded",
        "packed-lut-shared-threaded",
        "packed-lut-preindexed-threaded",
    ],
)
def test_native_integer_qualification_matches_explicit_sum(name):
    try:
        backend = resolve_backend(name)
    except RuntimeError as error:
        if "require" in str(error):
            pytest.skip(str(error))
        raise
    backend.thread_count = 1
    inputs, packed, _ = worker.synthetic_projection(2, 35, 12)
    fixed, _ = quantize_activations_fixed(inputs)
    expected = fixed.to(torch.int64) @ unpack_ternary_weights(packed).to(torch.int64).T
    actual = worker.integer_accumulators(backend, fixed, packed, 12)
    assert actual.dtype == torch.int64
    assert torch.equal(actual, expected)
    assert (
        worker.qualify_projection(
            backend,
            inputs,
            packed,
            12,
            lambda: pytest.fail("Must compare before rescaling"),
        )
        == "exact_integer_accumulators_against_packed_scalar"
    )


def test_qualification_rejects_integer_error_hidden_by_bf16(monkeypatch):
    inputs, packed, _ = worker.synthetic_projection(1, 7, 4)
    scalar, candidate = object(), object()
    monkeypatch.setattr(
        "bananamilkshakes.core.bitnet_backend.resolve_backend", lambda _: scalar
    )

    def accumulators(backend, *_):
        return torch.full((1, 4), 65536 + (backend is candidate), dtype=torch.int64)

    monkeypatch.setattr(worker, "integer_accumulators", accumulators)
    assert torch.equal(
        accumulators(scalar).to(torch.bfloat16),
        accumulators(candidate).to(torch.bfloat16),
    )
    with pytest.raises(RuntimeError, match="correctness check failed"):
        worker.qualify_projection(candidate, inputs, packed, 4, lambda: None)


def test_reference_self_consistency_rejects_nonfinite():
    inputs, packed, _ = worker.synthetic_projection(1, 7, 4)
    assert (
        worker.qualify_projection(None, inputs, packed, 4, lambda: torch.zeros(1, 4))
        == "reference_self_consistency"
    )
    with pytest.raises(RuntimeError, match="correctness check failed"):
        worker.qualify_projection(
            None, inputs, packed, 4, lambda: torch.full((1, 4), float("inf"))
        )


@pytest.mark.parametrize("backend", ["reference", "packed-scalar"])
def test_worker_model_free_subprocess_smoke(backend):
    result = subprocess.run(
        [
            sys.executable,
            str(Path(worker.__file__)),
            "--backend",
            backend,
            "--budget",
            "0.001",
            "--rows",
            "2",
            "--input-width",
            "35",
            "--output-width",
            "12",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    report = json.loads(result.stdout)
    assert result.stderr == ""
    assert report["backend"] == backend
    assert report["shape_class"] == {"tokens": 2, "input_width": 35, "output_width": 12}
    assert 1 <= report["sample_count"] <= 5
    assert len(report["warm_samples_seconds"]) == report["sample_count"]
    assert all(value >= 0 for value in report["warm_samples_seconds"])
    assert report["instrumented"] is False
    assert report["correctness_check"] == (
        "reference_self_consistency"
        if backend == "reference"
        else "exact_integer_accumulators_against_packed_scalar"
    )
