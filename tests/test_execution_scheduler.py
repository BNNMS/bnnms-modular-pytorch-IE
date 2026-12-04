"""Sequential execution scheduler tests with synthetic and tiny CPU models."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from bananamilkshakes.core.foundation import ARCHITECTURE, Foundation, FoundationConfig
from bananamilkshakes.core.foundation_checkpoint import state_fingerprint
from bananamilkshakes.runtime import execution_scheduler as scheduler_module
from bananamilkshakes.runtime.batched_execution import decode_sessions
from bananamilkshakes.runtime.execution_scheduler import (
    ExecutionPhase,
    SequentialExecutionScheduler,
)
from bananamilkshakes.runtime.inference import InferenceSession
from bananamilkshakes.runtime.residency import ModelResidencyManager


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _small_foundation():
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


def _synthetic_adapters(tmp_path, model):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"fixture":"scheduler-v1"}', encoding="utf-8")
    tokenizer_digest = sha256(tokenizer.read_bytes()).hexdigest()
    base_digest = state_fingerprint(model.state_dict())
    site = "blocks.0.attention.q_proj"
    paths = {}
    for name, output, sign in (("adapter-a", 0, 1.0), ("adapter-b", 3, -1.0)):
        a = torch.zeros((2, model.config.width), dtype=torch.float32)
        a[0, 0] = 1.0
        a[1, 1] = 1.0
        b = torch.zeros((model.config.width, 2), dtype=torch.float32)
        b[output, 0] = 16.0 * sign
        b[(output + 1) % model.config.width, 1] = 8.0 * sign
        directory = tmp_path / name
        directory.mkdir()
        weights_path = directory / "adapter.safetensors"
        save_file({f"{site}.A.weight": a, f"{site}.B.weight": b}, weights_path)
        manifest = {
            "schema_version": 1,
            "module_id": name,
            "module_version": 1,
            "module_type": "lora",
            "architecture": {"id": ARCHITECTURE, "config": asdict(model.config)},
            "base_sha256": base_digest,
            "tokenizer_sha256": tokenizer_digest,
            "hook_contract_version": 1,
            "weights": {
                "path": weights_path.name,
                "sha256": sha256(weights_path.read_bytes()).hexdigest(),
                "format": "safetensors",
                "dtype": "float32",
            },
            "hyperparameters": {"rank": 2, "alpha": 2.0},
            "sites": [
                {
                    "id": site,
                    "input_dim": model.config.width,
                    "output_dim": model.config.width,
                }
            ],
            "parameters": {
                f"{site}.A.weight": [2, model.config.width],
                f"{site}.B.weight": [model.config.width, 2],
            },
            "execution": "single-active",
            "cache_policy": "invalidate-on-active-change",
        }
        manifest_path = directory / "module.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        paths[name] = manifest_path
    return tokenizer, paths


class _FakeSession:
    """Small deterministic stand-in for the public InferenceSession methods."""

    def __init__(self, model):
        self.model = model
        self.metadata = SimpleNamespace(config=SimpleNamespace(max_seq_len=64))
        self.adapter_offset = 0
        self.fail_prefill = False
        self.fail_decode = False
        self.block_decode = False
        self.decode_started = threading.Event()
        self.release_decode = threading.Event()
        self.prefill_calls = 0
        self.decode_calls = 0
        self.close_calls = 0
        self._next_token = 0

    @staticmethod
    def _logits(token_id):
        logits = torch.full((1, 1, 16), -1.0)
        logits[0, 0, token_id % 16] = 1.0
        return logits

    def prefill_for_generation(self, prompt):
        self.prefill_calls += 1
        if self.fail_prefill:
            raise RuntimeError("synthetic prefill failure")
        self._next_token = (int(prompt[0, -1].item()) + self.adapter_offset) % 16
        return self._logits(self._next_token)

    def decode(self, tokens):
        self.decode_calls += 1
        if self.block_decode:
            self.decode_started.set()
            if not self.release_decode.wait(timeout=3):
                raise TimeoutError("synthetic decode gate was not released")
        if self.fail_decode:
            raise RuntimeError("synthetic decode failure")
        self._next_token = (int(tokens[0, 0].item()) + 1 + self.adapter_offset) % 16
        return self._logits(self._next_token)

    def close(self):
        self.close_calls += 1


def _fake_scheduler(capacity=2):
    model = object()
    sessions = []
    manager = ModelResidencyManager()

    def factory(shared_model):
        assert shared_model is model
        session = _FakeSession(shared_model)
        sessions.append(session)
        return session

    residency_id = manager.register_model(model, session_factory=factory)
    scheduler = SequentialExecutionScheduler(manager, residency_id, capacity=capacity)
    return scheduler, manager, model, residency_id, sessions


def _advance_until_idle(scheduler, max_steps=100):
    events = scheduler.advance(max_steps)
    assert len(events) < max_steps, (
        "scheduler did not become idle within the step bound"
    )
    assert scheduler.step() is None
    return events


def test_single_request_matches_existing_inference_generation():
    model = _small_foundation()
    manager = ModelResidencyManager()
    factory_models = []

    def factory(shared_model):
        factory_models.append(shared_model)
        return InferenceSession(shared_model)

    residency_id = manager.register_model(model, session_factory=factory)
    scheduler = SequentialExecutionScheduler(manager, residency_id, capacity=1)
    prompt = torch.tensor([[1, 2, 5]])
    expected_session = InferenceSession(model)
    expected = expected_session.generate(prompt, 4)

    request_id = scheduler.submit(prompt, 4)
    events = _advance_until_idle(scheduler)
    result = scheduler.snapshot().requests[request_id]

    assert result.phase is ExecutionPhase.COMPLETED
    assert result.generated_tokens == tuple(expected[0, prompt.size(1) :].tolist())
    assert [event.operation for event in events] == [
        "prefill",
        "decode",
        "decode",
        "decode",
        "decode",
    ]
    assert factory_models == [model]
    assert manager.list_sessions(residency_id) == ()
    assert len(manager.list_residencies()) == 1
    expected_session.close()
    scheduler.close()
    manager.unload_model(residency_id)


def test_interleaved_requests_match_isolated_outputs_and_rotate_fairly():
    model = _small_foundation()
    manager = ModelResidencyManager()
    factory_models = []
    sessions = []

    def factory(shared_model):
        factory_models.append(shared_model)
        session = InferenceSession(shared_model)
        sessions.append(session)
        return session

    residency_id = manager.register_model(model, session_factory=factory)
    scheduler = SequentialExecutionScheduler(manager, residency_id, capacity=2)
    prompt_a = torch.tensor([[1, 2]])
    prompt_b = torch.tensor([[4, 6, 8]])
    budget_a, budget_b = 2, 4
    expected_a_session, expected_b_session = (
        InferenceSession(model),
        InferenceSession(model),
    )
    expected_a = expected_a_session.generate(prompt_a, budget_a)
    expected_b = expected_b_session.generate(prompt_b, budget_b)

    request_a = scheduler.submit(prompt_a, budget_a)
    request_b = scheduler.submit(prompt_b, budget_b)
    events = _advance_until_idle(scheduler)
    snapshot = scheduler.snapshot()

    assert snapshot.requests[request_a].generated_tokens == tuple(
        expected_a[0, prompt_a.size(1) :].tolist()
    )
    assert snapshot.requests[request_b].generated_tokens == tuple(
        expected_b[0, prompt_b.size(1) :].tolist()
    )
    decode_order = [event.request_id for event in events if event.operation == "decode"]
    assert decode_order == [
        request_a,
        request_b,
        request_a,
        request_b,
        request_b,
        request_b,
    ]
    assert snapshot.requests[request_a].max_new_tokens == budget_a
    assert snapshot.requests[request_b].max_new_tokens == budget_b
    assert all(shared is model for shared in factory_models)
    assert len({id(session) for session in sessions}) == 2
    assert manager.list_sessions(residency_id) == ()
    assert manager.list_residencies()[0].model_identity == id(model)
    expected_a_session.close()
    expected_b_session.close()
    scheduler.close()
    manager.unload_model(residency_id)


def test_adapter_configuration_is_per_session_and_keeps_generation_isolated(tmp_path):
    model = _small_foundation()
    tokenizer, adapter_paths = _synthetic_adapters(tmp_path, model)
    manager = ModelResidencyManager()
    factory_models = []
    sessions = []

    def factory(shared_model):
        factory_models.append(shared_model)
        session = InferenceSession(shared_model, tokenizer_path=tokenizer)
        sessions.append(session)
        return session

    residency_id = manager.register_model(model, session_factory=factory)
    scheduler = SequentialExecutionScheduler(manager, residency_id, capacity=2)
    configured = []

    def configure(adapter_path):
        def apply(session):
            info = session.load_adapter(adapter_path)
            session.attach_adapter(info.name)
            session.activate_adapter()
            configured.append((info.name, session.state.active_adapter))

        return apply

    prompt_a = torch.tensor([[2, 4, 6]])
    prompt_b = torch.tensor([[3, 5]])
    configure_a = configure(adapter_paths["adapter-a"])
    configure_b = configure(adapter_paths["adapter-b"])
    expected_a, expected_b = (
        InferenceSession(model, tokenizer_path=tokenizer),
        InferenceSession(model, tokenizer_path=tokenizer),
    )
    for session, path in (
        (expected_a, adapter_paths["adapter-a"]),
        (expected_b, adapter_paths["adapter-b"]),
    ):
        info = session.load_adapter(path)
        session.attach_adapter(info.name)
        session.activate_adapter()

    request_a = scheduler.submit(prompt_a, 3, configure_session=configure_a)
    request_b = scheduler.submit(prompt_b, 2, configure_session=configure_b)
    _advance_until_idle(scheduler)
    snapshot = scheduler.snapshot()
    actual_a = snapshot.requests[request_a].generated_tokens
    actual_b = snapshot.requests[request_b].generated_tokens

    assert actual_a == tuple(
        expected_a.generate(prompt_a, 3)[0, prompt_a.size(1) :].tolist()
    )
    assert actual_b == tuple(
        expected_b.generate(prompt_b, 2)[0, prompt_b.size(1) :].tolist()
    )
    assert {name for name, active in configured if name == active} == {
        "adapter-a",
        "adapter-b",
    }
    assert all(shared is model for shared in factory_models)
    assert len(sessions) == 2
    assert manager.list_sessions(residency_id) == ()
    expected_a.close()
    expected_b.close()
    scheduler.close()
    manager.unload_model(residency_id)


def test_capacity_blocks_pending_work_and_close_cleans_sessions_once():
    scheduler, manager, _model, residency_id, sessions = _fake_scheduler(capacity=1)
    first = scheduler.submit(torch.tensor([[1, 2]]), 1)
    second = scheduler.submit(torch.tensor([[3, 4]]), 1)

    assert scheduler.step().operation == "prefill"
    assert scheduler.snapshot().pending_ids == (second,)
    assert scheduler.snapshot().active_ids == frozenset({first})
    assert scheduler.step().operation == "decode"
    assert scheduler.snapshot().requests[first].phase is ExecutionPhase.COMPLETED
    assert sessions[0].close_calls == 1

    assert scheduler.step().operation == "prefill"
    scheduler.close()
    scheduler.close()
    assert scheduler.snapshot().requests[second].phase is ExecutionPhase.CANCELLED
    assert sessions[1].close_calls == 1
    assert scheduler.snapshot().active_ids == frozenset()
    assert manager.list_sessions(residency_id) == ()
    assert len(manager.list_residencies()) == 1
    manager.unload_model(residency_id)


def test_pending_and_active_cancellation_have_distinct_cleanup_timing():
    scheduler, manager, _model, residency_id, sessions = _fake_scheduler(capacity=1)
    pending = scheduler.submit(torch.tensor([[1, 2]]), 2)
    assert scheduler.cancel(pending) is True
    assert scheduler.snapshot().pending_ids == ()
    assert scheduler.snapshot().requests[pending].phase is ExecutionPhase.CANCELLED
    assert sessions == []

    active = scheduler.submit(torch.tensor([[3, 4]]), 2)
    scheduler.step()
    assert scheduler.snapshot().requests[active].phase is ExecutionPhase.READY
    assert scheduler.cancel(active) is True
    assert scheduler.snapshot().active_ids == frozenset()
    assert scheduler.snapshot().requests[active].phase is ExecutionPhase.CANCELLED
    assert sessions[0].close_calls == 1
    assert scheduler.cancel(active) is False
    scheduler.close()
    manager.unload_model(residency_id)


def test_cancellation_during_decode_keeps_capacity_until_call_returns():
    scheduler, manager, _model, residency_id, sessions = _fake_scheduler(capacity=1)
    request_id = scheduler.submit(torch.tensor([[1, 2]]), 3)
    scheduler.step()
    session = sessions[0]
    session.block_decode = True
    events = []
    errors = queue.Queue()

    def decode_step():
        try:
            events.append(scheduler.step())
        except Exception as error:  # noqa: BLE001 - surface worker errors to pytest thread
            errors.put(error)

    worker = threading.Thread(target=decode_step)
    worker.start()
    assert session.decode_started.wait(timeout=2)

    assert scheduler.cancel(request_id) is True
    snapshot = scheduler.snapshot()
    assert snapshot.active_ids == frozenset({request_id})
    assert len(scheduler) == 1
    assert session.close_calls == 0

    session.release_decode.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    if not errors.empty():
        raise errors.get()
    assert events[0].phase is ExecutionPhase.CANCELLED
    assert scheduler.snapshot().active_ids == frozenset()
    assert scheduler.snapshot().requests[request_id].generated_tokens == ()
    assert session.close_calls == 1
    scheduler.close()
    manager.unload_model(residency_id)


def test_prefill_failure_isolated_and_decode_failure_does_not_poison_peer():
    scheduler, manager, _model, residency_id, sessions = _fake_scheduler(capacity=2)
    fail_prefill = scheduler.submit(
        torch.tensor([[1, 2]]),
        2,
        configure_session=lambda session: setattr(session, "fail_prefill", True),
    )
    healthy = scheduler.submit(torch.tensor([[3, 4]]), 2)
    assert scheduler.step().phase is ExecutionPhase.FAILED
    assert sessions[0].close_calls == 1
    assert scheduler.step().operation == "prefill"
    assert scheduler.snapshot().requests[fail_prefill].phase is ExecutionPhase.FAILED
    assert scheduler.step().operation == "decode"
    assert scheduler.step().operation == "decode"
    assert scheduler.snapshot().requests[healthy].phase is ExecutionPhase.COMPLETED
    assert sessions[1].close_calls == 1

    fail_decode = scheduler.submit(
        torch.tensor([[5, 6]]),
        2,
        configure_session=lambda session: setattr(session, "fail_decode", True),
    )
    peer = scheduler.submit(torch.tensor([[7, 8]]), 2)
    assert scheduler.step().operation == "prefill"
    assert scheduler.step().operation == "prefill"
    assert scheduler.step().phase is ExecutionPhase.FAILED
    assert scheduler.snapshot().requests[fail_decode].phase is ExecutionPhase.FAILED
    assert sessions[2].close_calls == 1
    assert scheduler.step().operation == "decode"
    assert scheduler.step().operation == "decode"
    assert scheduler.snapshot().requests[peer].phase is ExecutionPhase.COMPLETED
    assert sessions[3].close_calls == 1
    scheduler.close()
    assert manager.list_sessions(residency_id) == ()
    manager.unload_model(residency_id)


def test_empty_scheduler_and_repeated_request_cycles():
    scheduler, manager, _model, residency_id, sessions = _fake_scheduler(capacity=1)
    assert scheduler.step() is None
    assert scheduler.advance(0) == ()
    for seed in (1, 5, 9):
        request_id = scheduler.submit(torch.tensor([[seed, seed + 1]]), 1)
        events = scheduler.advance(4)
        assert [event.operation for event in events] == ["prefill", "decode"]
        assert (
            scheduler.snapshot().requests[request_id].phase is ExecutionPhase.COMPLETED
        )
    assert [session.close_calls for session in sessions] == [1, 1, 1]
    scheduler.close()
    assert manager.list_sessions(residency_id) == ()
    manager.unload_model(residency_id)


def test_configuration_callback_runs_without_scheduler_state_lock():
    scheduler, manager, _model, residency_id, _sessions = _fake_scheduler(capacity=1)
    snapshots = []

    def configure(_session):
        snapshots.append(scheduler.snapshot())

    request_id = scheduler.submit(
        torch.tensor([[1, 2]]), 1, configure_session=configure
    )
    assert scheduler.step().operation == "prefill"
    assert snapshots and snapshots[0].active_ids == frozenset({request_id})
    scheduler.close()
    manager.unload_model(residency_id)


def _real_batch_scheduler(model, *, capacity=2, max_batch_size=2, tokenizer_path=None):
    manager = ModelResidencyManager()
    sessions = []

    def factory(shared_model):
        assert shared_model is model
        session = InferenceSession(shared_model, tokenizer_path=tokenizer_path)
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


def test_step_batch_groups_compatible_sessions_and_matches_isolated_outputs(
    monkeypatch,
):
    model = _small_foundation()
    scheduler, manager, residency_id, _sessions = _real_batch_scheduler(model)
    original_decode_sessions = decode_sessions
    shared_calls = []

    def count_shared_calls(sessions, tokens, **kwargs):
        shared_calls.append((len(sessions), tuple(tokens.shape)))
        return original_decode_sessions(sessions, tokens, **kwargs)

    monkeypatch.setattr(scheduler_module, "decode_sessions", count_shared_calls)
    prompts = (torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]]))
    expected = []
    request_ids = []
    expected_sessions = []
    for prompt in prompts:
        reference = InferenceSession(model)
        expected_sessions.append(reference)
        expected.append(reference.generate(prompt, 2)[0, prompt.size(1) :].tolist())
        request_ids.append(scheduler.submit(prompt, 2))

    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"
    first_decode = scheduler.step_batch()
    assert [event.request_id for event in first_decode] == request_ids
    assert all(event.operation == "decode" for event in first_decode)
    assert shared_calls == [(2, (2, 1))]

    second_decode = scheduler.step_batch()
    assert [event.request_id for event in second_decode] == request_ids
    assert all(event.phase is ExecutionPhase.COMPLETED for event in second_decode)
    assert shared_calls == [(2, (2, 1)), (2, (2, 1))]
    for request_id, tokens in zip(request_ids, expected, strict=True):
        assert scheduler.request_snapshot(request_id).generated_tokens == tuple(tokens)

    for reference in expected_sessions:
        reference.close()
    scheduler.close()
    manager.unload_model(residency_id)


def test_step_batch_rotates_past_incompatible_adapter_group(tmp_path, monkeypatch):
    model = _small_foundation()
    tokenizer, adapter_paths = _synthetic_adapters(tmp_path, model)
    scheduler, manager, residency_id, _sessions = _real_batch_scheduler(
        model, tokenizer_path=tokenizer
    )
    original_decode_sessions = decode_sessions
    shared_groups = []

    def record_group(sessions, tokens, **kwargs):
        shared_groups.append(len(sessions))
        return original_decode_sessions(sessions, tokens, **kwargs)

    monkeypatch.setattr(scheduler_module, "decode_sessions", record_group)

    def configure(adapter_path):
        def apply(session):
            info = session.load_adapter(adapter_path)
            session.attach_adapter(info.name)
            session.activate_adapter()

        return apply

    prompt = torch.tensor([[2, 4, 6]])
    request_a = scheduler.submit(
        prompt, 2, configure_session=configure(adapter_paths["adapter-a"])
    )
    request_b = scheduler.submit(
        prompt, 2, configure_session=configure(adapter_paths["adapter-b"])
    )
    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"

    first_group = scheduler.step_batch()
    second_group = scheduler.step_batch()
    assert tuple(event.request_id for event in first_group) == (request_a,)
    assert tuple(event.request_id for event in second_group) == (request_b,)
    assert shared_groups == [1, 1]

    scheduler.close()
    assert manager.list_sessions(residency_id) == ()
    manager.unload_model(residency_id)


def test_step_batch_cancellation_after_shared_call_skips_cancelled_output(
    monkeypatch,
):
    model = _small_foundation()
    scheduler, manager, residency_id, _sessions = _real_batch_scheduler(model)
    output_ids = []
    request_a = scheduler.submit(
        torch.tensor([[1, 2, 3]]),
        2,
        on_token=lambda rid, _token: output_ids.append(rid),
    )
    request_b = scheduler.submit(
        torch.tensor([[4, 5, 6]]),
        2,
        on_token=lambda rid, _token: output_ids.append(rid),
    )
    assert scheduler.step_batch()[0].operation == "prefill"
    assert scheduler.step_batch()[0].operation == "prefill"

    shared_call_finished = threading.Event()
    release_output_delivery = threading.Event()
    original_decode_sessions = decode_sessions

    def pause_before_output_delivery(sessions, tokens, **kwargs):
        result = original_decode_sessions(sessions, tokens, **kwargs)
        shared_call_finished.set()
        if not release_output_delivery.wait(timeout=3):
            raise TimeoutError("test did not release batched output delivery")
        return result

    monkeypatch.setattr(
        scheduler_module, "decode_sessions", pause_before_output_delivery
    )
    result_queue = queue.Queue()
    worker = threading.Thread(target=lambda: result_queue.put(scheduler.step_batch()))
    worker.start()
    assert shared_call_finished.wait(timeout=2)
    assert scheduler.cancel(request_a)
    assert scheduler.snapshot().active_ids == frozenset({request_a, request_b})
    release_output_delivery.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    events = result_queue.get_nowait()

    assert tuple(event.request_id for event in events) == (request_a, request_b)
    assert events[0].phase is ExecutionPhase.CANCELLED
    assert events[1].phase is ExecutionPhase.READY
    assert output_ids == [request_b]
    assert scheduler.snapshot().active_ids == frozenset({request_b})
    scheduler.close()
    assert manager.list_sessions(residency_id) == ()
    manager.unload_model(residency_id)
