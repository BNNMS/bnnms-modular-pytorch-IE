"""Integration tests for equal-length batching through the request scheduler."""

from __future__ import annotations

import pytest
import torch

from bananamilkshakes.core.foundation import Foundation, FoundationConfig
from bananamilkshakes.runtime.execution_scheduler import (
    ExecutionPhase,
    SequentialExecutionScheduler,
)
from bananamilkshakes.runtime.inference import InferenceSession
from bananamilkshakes.runtime.residency import ModelResidencyManager


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _foundation():
    config = FoundationConfig(
        vocab_size=31,
        max_seq_len=24,
        width=8,
        heads=2,
        layers=2,
        hidden_width=12,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(451025)
        model = Foundation(config)
    model.eval()
    return model


def _scheduler(model, *, max_batch_size=2, capacity=2):
    manager = ModelResidencyManager()
    sessions = []

    def factory(shared_model):
        assert shared_model is model
        session = InferenceSession(shared_model)
        sessions.append(session)
        return session

    residency_id = manager.register_model(model, session_factory=factory)
    scheduler = SequentialExecutionScheduler(
        manager,
        residency_id,
        capacity=capacity,
        max_batch_size=max_batch_size,
    )
    return scheduler, manager, residency_id, sessions


def test_batch_size_one_matches_sequential_outputs_and_turn_order():
    model = _foundation()
    scheduler, manager, residency_id, _sessions = _scheduler(model, max_batch_size=1)
    prompts = (torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]]))
    references = [InferenceSession(model) for _ in prompts]
    expected = [
        tuple(reference.generate(prompt, 2)[0, prompt.size(1) :].tolist())
        for reference, prompt in zip(references, prompts, strict=True)
    ]
    request_ids = [scheduler.submit(prompt, 2) for prompt in prompts]

    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"
    decode_groups = [scheduler.step_batch() for _ in range(4)]
    assert [group[0].request_id for group in decode_groups] == [
        request_ids[0],
        request_ids[1],
        request_ids[0],
        request_ids[1],
    ]
    assert all(len(group) == 1 for group in decode_groups)
    assert all(
        group[0].phase is ExecutionPhase.COMPLETED for group in decode_groups[2:]
    )
    for request_id, tokens in zip(request_ids, expected, strict=True):
        assert scheduler.request_snapshot(request_id).generated_tokens == tokens

    for reference in references:
        reference.close()
    scheduler.close()
    manager.unload_model(residency_id)


def test_incompatible_prompt_lengths_still_rotate_round_robin(monkeypatch):
    model = _foundation()
    scheduler, manager, residency_id, _sessions = _scheduler(model)
    request_a = scheduler.submit(torch.tensor([[1, 2]]), 2)
    request_b = scheduler.submit(torch.tensor([[3, 4, 5]]), 2)
    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"

    forward_calls = []
    original_forward = model.forward_with_kv

    def count_forwards(*args, **kwargs):
        forward_calls.append(args[0].shape[0])
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_with_kv", count_forwards)
    first = scheduler.step_batch()
    second = scheduler.step_batch()
    assert tuple(event.request_id for event in first) == (request_a,)
    assert tuple(event.request_id for event in second) == (request_b,)
    assert forward_calls == [1, 1]

    scheduler.close()
    manager.unload_model(residency_id)


def test_shared_forward_failure_fails_only_selected_compatible_group(monkeypatch):
    model = _foundation()
    scheduler, manager, residency_id, sessions = _scheduler(model)
    request_ids = [
        scheduler.submit(torch.tensor([[1, 2, 3]]), 2),
        scheduler.submit(torch.tensor([[4, 5, 6]]), 2),
    ]
    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"

    def fail_forward(*_args, **_kwargs):
        raise RuntimeError("synthetic shared decode failure")

    monkeypatch.setattr(model, "forward_with_kv", fail_forward)
    events = scheduler.step_batch()
    assert tuple(event.request_id for event in events) == tuple(request_ids)
    assert all(event.phase is ExecutionPhase.FAILED for event in events)
    assert all(
        scheduler.request_snapshot(request_id).phase is ExecutionPhase.FAILED
        for request_id in request_ids
    )
    assert manager.list_sessions(residency_id) == ()
    assert len(sessions) == 2
    scheduler.close()
    manager.unload_model(residency_id)


def test_output_callback_failure_does_not_fail_compatible_peer():
    model = _foundation()
    scheduler, manager, residency_id, _sessions = _scheduler(model)
    delivered = []

    def fail_first(_request_id, _token):
        raise RuntimeError("synthetic callback failure")

    request_a = scheduler.submit(torch.tensor([[1, 2, 3]]), 2, on_token=fail_first)
    request_b = scheduler.submit(
        torch.tensor([[4, 5, 6]]),
        2,
        on_token=lambda request_id, _token: delivered.append(request_id),
    )
    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"
    events = scheduler.step_batch()

    assert tuple(event.request_id for event in events) == (request_a, request_b)
    assert events[0].phase is ExecutionPhase.FAILED
    assert events[1].phase is ExecutionPhase.READY
    assert delivered == [request_b]
    assert scheduler.snapshot().active_ids == frozenset({request_b})
    scheduler.close()
    manager.unload_model(residency_id)


def test_batched_requests_keep_independent_token_budgets_and_membership():
    model = _foundation()
    scheduler, manager, residency_id, _sessions = _scheduler(model)
    prompts = (torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]]))
    budgets = (1, 3)
    references = [InferenceSession(model) for _ in prompts]
    expected = [
        tuple(reference.generate(prompt, budget)[0, prompt.size(1) :].tolist())
        for reference, prompt, budget in zip(references, prompts, budgets, strict=True)
    ]
    request_ids = [
        scheduler.submit(prompt, budget)
        for prompt, budget in zip(prompts, budgets, strict=True)
    ]
    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"

    first = scheduler.step_batch()
    assert tuple(event.request_id for event in first) == tuple(request_ids)
    assert first[0].phase is ExecutionPhase.COMPLETED
    assert first[1].phase is ExecutionPhase.READY
    next_events = (scheduler.step_batch(), scheduler.step_batch())
    assert all(len(events) == 1 for events in next_events)
    assert all(events[0].request_id == request_ids[1] for events in next_events)
    assert next_events[-1][0].phase is ExecutionPhase.COMPLETED

    for request_id, tokens in zip(request_ids, expected, strict=True):
        assert scheduler.request_snapshot(request_id).generated_tokens == tokens
    for reference in references:
        reference.close()
    scheduler.close()
    manager.unload_model(residency_id)
