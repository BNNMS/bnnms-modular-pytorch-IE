import argparse
from types import SimpleNamespace

import pytest
import resumable_cases
import torch
from scripts import benchmark_bitnet


def test_profile_timing_delta_keeps_prefill_and_decode_intervals_separate():
    timings = {"attention_seconds": 0.0, "packed_kernel_seconds": 0.0}

    class Session:
        def __init__(self, _model):
            pass

        def generate_stream(self, _tokens, _generated):
            timings["attention_seconds"] += 0.25
            timings["packed_kernel_seconds"] += 0.2
            yield "prefill-token"
            timings["attention_seconds"] += 0.75
            timings["packed_kernel_seconds"] += 0.6
            yield "decode-token"

        def close(self):
            pass

    _, decode_times, profile = benchmark_bitnet._run_tokens(
        object(),
        object(),
        2,
        Session,
        profile_timings=timings,
        capture_profile=True,
    )

    assert len(decode_times) == 1
    assert profile["prefill"] == {
        "attention_seconds": pytest.approx(0.25),
        "packed_kernel_seconds": pytest.approx(0.2),
    }
    assert profile["decode"] == {
        "attention_seconds": pytest.approx(0.75),
        "packed_kernel_seconds": pytest.approx(0.6),
    }


def test_profile_timer_delta_omits_non_duration_counters():
    before = {"attention_seconds": 1.0, "native_worker_count": 4, "bytes": 128}
    after = {"attention_seconds": 1.4, "native_worker_count": 8, "bytes": 256}

    snapshot = benchmark_bitnet._profile_timing_snapshot(after)
    delta = benchmark_bitnet._profile_timing_delta(
        benchmark_bitnet._profile_timing_snapshot(before), snapshot
    )

    assert delta == {"attention_seconds": pytest.approx(0.4)}


def test_run_tokens_can_capture_generated_ids_and_separates_prefill_from_decode():
    class Session:
        def __init__(self, _model):
            self.closed = False

        def generate_stream(self, _tokens, count):
            assert count == 3
            yield torch.tensor([[7]])
            yield torch.tensor([[11]])
            yield torch.tensor([[2]])

        def close(self):
            self.closed = True

    prefill, decode_times, generated = benchmark_bitnet._run_tokens(
        object(),
        torch.tensor([[1, 3]]),
        3,
        Session,
        capture_token_ids=True,
    )

    assert prefill >= 0
    assert len(decode_times) == 2
    assert generated.tolist() == [[7, 11, 2]]


def test_resumable_shared_mode_is_part_of_case_identity_and_child_command(
    monkeypatch, tmp_path
):
    captured = {}

    def fake_run_resumable_cases(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        resumable_cases, "run_resumable_cases", fake_run_resumable_cases
    )
    args = SimpleNamespace(
        compare_adaptive=False,
        backends=("packed-avx2-int32-threaded",),
        prompt_lengths=(32,),
        generation_tokens=(16,),
        samples=3,
        model=tmp_path / "checkpoint",
        torch_interop_threads=1,
        cpu_affinity=None,
        profile_native=False,
        share_activation_quantization=True,
        capture_greedy_token_hash=True,
        output=tmp_path / "results.json",
        resume=False,
        case_timeout=60,
        total_timeout=120,
    )

    benchmark_bitnet._run_resumable(
        args, argparse.ArgumentParser(), args.backends, ((4, 1),)
    )

    case = captured["cases"][0]
    assert case["detail"]["share_activation_quantization"] is True
    assert captured["configuration"]["share_activation_quantization"] is True
    command = case["command"](tmp_path / "child.json")
    assert "--share-activation-quantization" in command
    assert "--capture-greedy-token-hash" in command
    assert captured["total_timeout"] == 120
