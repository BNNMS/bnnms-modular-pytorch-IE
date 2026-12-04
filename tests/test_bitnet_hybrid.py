import os

import pytest
import torch
from scripts.benchmark_hybrid_bitnet import _cpu_prefill, _summary, _teacher_summary
from scripts.qualify_bitnet_placements import _compare, _evaluate
from tests.test_bitnet import tiny_model

from bananamilkshakes.core.bitnet import BitNetModel
from bananamilkshakes.runtime.inference import CacheState, InferenceSession


def _cpu_transition_fixture(model=None):
    model = tiny_model() if model is None else model
    prefill_model = BitNetModel(model.config)
    prefill_model.load_state_dict(model.state_dict())
    object.__setattr__(model, "_prefill_model", prefill_model)
    model._prefill_device = torch.device("cpu")
    model._prefill_signature = model._weight_signature()
    return model


def test_cpu_transition_fixture_matches_reference_prefill_cache_decode_and_stream():
    reference_model = tiny_model()
    hybrid_model = _cpu_transition_fixture(reference_model)
    tokens = torch.tensor([[1, 4, 2]])
    reference = InferenceSession(reference_model)
    hybrid = InferenceSession(hybrid_model)

    expected_logits = reference.prefill(tokens)
    actual_logits = hybrid.prefill(tokens)
    assert torch.equal(actual_logits, expected_logits)
    assert hybrid.cached_length == tokens.size(1)
    for expected_layer, actual_layer in zip(
        reference._cache, hybrid._cache, strict=True
    ):
        for expected, actual in zip(expected_layer, actual_layer, strict=True):
            assert actual.device.type == "cpu"
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert torch.equal(actual, expected)

    token = expected_logits[:, -1].argmax(dim=-1, keepdim=True)
    assert torch.equal(hybrid.decode(token), reference.decode(token))
    expected_stream = InferenceSession(reference_model).generate(tokens, 2)
    actual_stream = torch.cat([tokens, *hybrid.generate_stream(tokens, 2)], dim=1)
    assert torch.equal(actual_stream, expected_stream)
    assert hybrid_model.hybrid_statistics()["kv_cache_transfer_bytes"] == 0
    reference.close()
    hybrid.close()


def test_final_position_prefill_matches_full_logits_and_preserves_cache():
    model = tiny_model()
    tokens = torch.tensor([[1, 4, 2, 7]])
    full_logits, full_cache = model.forward_with_kv(tokens)
    final_logits, final_cache = model.forward_with_kv_last(tokens)
    assert torch.equal(final_logits, full_logits[:, -1:, :])
    for full_layer, final_layer in zip(full_cache, final_cache, strict=True):
        for full_tensor, final_tensor in zip(full_layer, final_layer, strict=True):
            assert torch.equal(full_tensor, final_tensor)

    generated_prefill = InferenceSession(model)
    assert torch.equal(generated_prefill.prefill_for_generation(tokens), final_logits)
    assert generated_prefill.cached_length == tokens.size(1)
    generated_prefill.close()

    expected = InferenceSession(model)
    full_prefill = expected.prefill(tokens)
    token = full_prefill[:, -1].argmax(-1, keepdim=True)
    expected.decode(token)
    actual = InferenceSession(model).generate(tokens, 1)
    assert torch.equal(actual, torch.cat((tokens, token), dim=1))
    expected.close()


def test_hybrid_generation_prefill_requests_only_final_logits():
    model = _cpu_transition_fixture()
    replica = model._prefill_model
    original = replica.forward_with_kv_last
    observed = []

    def record(tokens):
        result = original(tokens)
        observed.append(result[0].shape[1])
        return result

    replica.forward_with_kv_last = record
    session = InferenceSession(model)
    session.generate(torch.tensor([[1, 4, 2, 7]]), 1)
    assert observed == [1]
    session.close()


def test_transition_failure_invalidates_cache_and_can_fall_back_to_cpu():
    model = _cpu_transition_fixture()
    session = InferenceSession(model)
    replica = model._prefill_model
    forward = replica.forward_with_kv
    attempts = 0

    def fail_once(tokens):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("synthetic transfer failure")
        return forward(tokens)

    replica.forward_with_kv = fail_once
    tokens = torch.tensor([[1, 2]])
    with pytest.raises(
        RuntimeError, match="Hybrid BitNet prefill or cache transfer failed"
    ):
        session.prefill(tokens)
    assert session.state.cache_state is CacheState.INVALIDATED

    model.disable_hybrid()
    assert torch.equal(session.prefill(tokens), model.forward(tokens))
    assert session.state.cache_state is CacheState.READY
    session.close()


def test_release_after_prefill_keeps_cpu_cache_decodable():
    model = _cpu_transition_fixture()
    model._release_prefill_model_after_prefill = True
    session = InferenceSession(model)
    logits = session.prefill(torch.tensor([[2, 3]]))
    assert model._prefill_model is None
    token = logits[:, -1].argmax(dim=-1, keepdim=True)
    assert session.decode(token).device.type == "cpu"
    session.close()


def test_hybrid_requires_gpu_prefill_and_cpu_model_residency():
    model = tiny_model()
    with pytest.raises(ValueError, match="requires CUDA/HIP prefill"):
        model.configure_hybrid(prefill_device="cpu")


def test_hybrid_cpu_transition_keeps_input_validation_errors():
    model = _cpu_transition_fixture()
    session = InferenceSession(model)
    with pytest.raises(ValueError, match="int64"):
        session.prefill(torch.tensor([[1.0]]))
    with pytest.raises(ValueError, match="vocabulary"):
        session.prefill(torch.tensor([[model.config.vocab_size]]))
    session.close()


def test_hybrid_benchmark_summary_reports_prefill_and_cached_decode():
    report = _summary([(0.5, [0.25, 0.5], 1.25)], 8, 3)
    assert report["prefill_tokens_per_second"] == 16
    assert report["decode_tokens_per_second"] == pytest.approx(8 / 3)
    assert report["samples"] == 1


def test_hybrid_benchmark_profile_marks_missing_counters_unavailable():
    empty = {
        "packed_kernel_seconds": 0.0,
        "packed_validation_seconds": 0.0,
        "thread_scheduling_seconds": 0.0,
    }
    missing = _summary(
        [(0.5, [0.25], 1.0)], 8, 2, profiles=[empty], native_backend=False
    )
    assert missing["native_profile_status"] == "unavailable_or_not_used"
    assert missing["packed_kernel_seconds_median"] is None
    assert missing["packed_validation_seconds_median"] is None
    available = _summary(
        [(0.5, [0.25], 1.0)],
        8,
        2,
        profiles=[empty | {"packed_kernel_seconds": 0.1}],
        native_backend=True,
        validation_profiled=True,
    )
    assert available["native_profile_status"] == "available"
    assert available["packed_kernel_seconds_median"] == 0.1
    assert available["packed_validation_seconds_median"] == 0.0


def test_teacher_forced_profile_is_reported_separately_from_generation():
    report = _teacher_summary(
        [
            {
                "decode_seconds": [0.2],
                "prefill_cache_layout": [],
                "native_profile": {
                    "packed_kernel_seconds": 0.3,
                    "packed_validation_seconds": 0.04,
                    "thread_scheduling_seconds": 0.01,
                },
            }
        ],
        native_backend=True,
        validation_profiled=True,
    )
    assert report["decode_tokens_per_second"] == 5
    assert report["packed_kernel_seconds_median"] == 0.3


def test_placement_qualification_reports_logits_cache_and_greedy_parity():
    model = tiny_model()
    tokens = torch.tensor([[1, 4, 2]])
    sequence = InferenceSession(model).generate(tokens, 2)
    continuation = sequence[:, tokens.size(1) :]
    reference = _evaluate(model, tokens, continuation, device=torch.device("cpu"))
    candidate = _evaluate(model, tokens, continuation, device=torch.device("cpu"))
    report = _compare(candidate, reference)
    assert report["logits"]["max_absolute_error"] == 0
    assert report["cache"]["max_absolute_error"] == 0
    assert report["greedy_sequence_agreement"] is True
    assert candidate["final_position_only"]["cache_equal_to_full_prefill"] is True


def test_benchmark_cpu_mode_restores_hybrid_prefill_selection():
    model = _cpu_transition_fixture()
    original = model._prefill_device
    with _cpu_prefill(model):
        assert model._prefill_device is None
    assert model._prefill_device == original


def test_lut_backend_runs_through_hybrid_cpu_fixture_and_cleans_session():
    reference_model = tiny_model()
    candidate_model = _cpu_transition_fixture(reference_model)
    candidate_model.set_execution_backend("packed-lut-threaded", threads=2)
    tokens = torch.tensor([[1, 4, 2]])
    reference = InferenceSession(reference_model)
    candidate = InferenceSession(candidate_model)
    try:
        expected = reference.generate(tokens, 2)
        actual = candidate.generate(tokens, 2)
        assert torch.equal(actual, expected)
        assert candidate.cached_length == tokens.size(1) + 2
    finally:
        reference.close()
        candidate.close()
    assert candidate._cache is None


def test_int32_backend_preserves_rocm_hybrid_prefill_and_cpu_decode():
    if os.environ.get("BNNMS_RUN_ROCM_TESTS") != "1":
        pytest.skip("ROCm test requires the coordinated GPU qualification window")
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("ROCm is unavailable")
    reference_model = tiny_model()
    candidate_model = BitNetModel(reference_model.config)
    candidate_model.load_state_dict(reference_model.state_dict(), strict=True)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    reference = candidate = None
    try:
        reference_model.configure_hybrid(
            prefill_device="cuda",
            decode_backend="packed-avx2-threaded",
            threads=2,
            release_prefill_model_after_prefill=True,
        )
        candidate_model.configure_hybrid(
            prefill_device="cuda",
            decode_backend="packed-avx2-int32-threaded",
            threads=2,
            release_prefill_model_after_prefill=True,
        )
        reference = InferenceSession(reference_model)
        candidate = InferenceSession(candidate_model)
        tokens = torch.tensor([[1, 4, 2]])
        expected = reference.generate(tokens, 2)
        actual = candidate.generate(tokens, 2)
        assert torch.equal(actual, expected)
        assert reference.cached_length == candidate.cached_length == tokens.size(1) + 2
        assert reference_model._prefill_model is None
        assert candidate_model._prefill_model is None
        assert candidate_model.execution_backend_name == "packed-avx2-int32-threaded"
        assert candidate_model.effective_native_worker_count in (1, 2)
    finally:
        if reference is not None:
            reference.close()
        if candidate is not None:
            candidate.close()
        reference_model.release_prefill_model()
        candidate_model.release_prefill_model()
        torch.set_num_threads(previous_threads)
