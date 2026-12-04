"""Atomic admission coordination tests using synthetic request IDs and workers."""

import queue
import threading
from uuid import UUID

import pytest
from test_scheduler_oracle import Scheduler

from bananamilkshakes.runtime import requests as requests_module
from bananamilkshakes.runtime.admission import AdmissionCoordinator
from bananamilkshakes.runtime.requests import RequestState


def _run_race(*operations):
    start = threading.Barrier(len(operations) + 1)
    errors = queue.Queue()
    results = {}
    results_lock = threading.Lock()

    def run(name, operation):
        try:
            start.wait(timeout=3)
            result = operation()
            with results_lock:
                results[name] = result
        except Exception as error:  # noqa: BLE001 - forward worker failures to the main test thread
            errors.put(error)

    threads = [
        threading.Thread(target=run, args=(name, operation))
        for name, operation in operations
    ]
    for thread in threads:
        thread.start()

    start_error = None
    try:
        start.wait(timeout=3)
    except threading.BrokenBarrierError as error:
        start_error = error
    for thread in threads:
        thread.join(timeout=5)

    alive = [thread.name for thread in threads if thread.is_alive()]
    if alive:
        raise AssertionError(f"race threads did not finish: {alive}")
    if start_error is not None:
        raise start_error
    if not errors.empty():
        raise errors.get()
    return results


def _assert_invariants(coordinator):
    snapshot = coordinator.snapshot()
    pending = set(snapshot.pending_ids)
    active = set(snapshot.active_ids)
    assert len(pending) == len(snapshot.pending_ids)
    assert pending.isdisjoint(active)
    assert len(active) <= coordinator.capacity
    assert all(snapshot.states[item] is RequestState.PENDING for item in pending)
    assert all(
        snapshot.states[item] in (RequestState.RUNNING, RequestState.CANCELLED)
        for item in active
    )
    assert len(coordinator) == len(active)
    return snapshot


def _assert_matches_oracle(coordinator, oracle):
    snapshot = _assert_invariants(coordinator)
    assert snapshot.pending_ids == tuple(oracle.pending)
    assert snapshot.active_ids == frozenset(oracle.active)
    assert dict(snapshot.states) == oracle.states


def test_submit_is_pending_unbounded_and_admission_is_explicit_fifo():
    coordinator = AdmissionCoordinator(capacity=1)
    submitted = [coordinator.submit() for _ in range(4)]
    snapshot = coordinator.snapshot()

    assert len(set(submitted)) == 4
    assert snapshot.pending_ids == tuple(submitted)
    assert all(snapshot.states[item] is RequestState.PENDING for item in submitted)
    assert coordinator.admit_next() == submitted[0]
    assert coordinator.admit_next() is None
    assert coordinator.snapshot().pending_ids == tuple(submitted[1:])
    assert coordinator.snapshot().active_ids == frozenset({submitted[0]})
    _assert_invariants(coordinator)


def test_duplicate_submission_uuid_collision_is_rejected_without_partial_state(
    monkeypatch,
):
    fixed_uuid = UUID("00000000-0000-4000-8000-000000000025")
    monkeypatch.setattr(requests_module.uuid, "uuid4", lambda: fixed_uuid)
    coordinator = AdmissionCoordinator(capacity=1)
    request_id = coordinator.submit()

    with pytest.raises(ValueError, match="Duplicate request ID"):
        coordinator.submit()
    assert coordinator.snapshot().pending_ids == (request_id,)
    assert dict(coordinator.snapshot().states) == {request_id: RequestState.PENDING}
    assert coordinator.admit_next() == request_id
    with pytest.raises(ValueError, match="Duplicate request ID"):
        coordinator.submit()
    assert coordinator.snapshot().active_ids == frozenset({request_id})
    assert coordinator.complete(request_id) is True
    with pytest.raises(ValueError, match="Duplicate request ID"):
        coordinator.submit()
    assert coordinator.snapshot().pending_ids == ()
    assert coordinator.snapshot().active_ids == frozenset()
    assert coordinator.state_of(request_id) is RequestState.COMPLETED
    _assert_invariants(coordinator)


def test_duplicate_submission_key_is_rejected_pending_active_and_terminal():
    coordinator = AdmissionCoordinator(capacity=1)
    request_id = coordinator.submit(submission_key="job-1")
    with pytest.raises(ValueError, match="Duplicate submission key"):
        coordinator.submit(submission_key="job-1")

    assert coordinator.admit_next() == request_id
    with pytest.raises(ValueError, match="Duplicate submission key"):
        coordinator.submit(submission_key="job-1")
    assert coordinator.complete(request_id) is True
    with pytest.raises(ValueError, match="Duplicate submission key"):
        coordinator.submit(submission_key="job-1")
    assert coordinator.snapshot().states[request_id] is RequestState.COMPLETED
    _assert_invariants(coordinator)


def test_concurrent_duplicate_submission_key_has_one_winner():
    coordinator = AdmissionCoordinator(capacity=1)

    def submit_once():
        try:
            return "accepted", coordinator.submit(submission_key="same-job")
        except ValueError:
            return "duplicate", None

    outcomes = _run_race(("first", submit_once), ("second", submit_once))
    assert sum(result[0] == "accepted" for result in outcomes.values()) == 1
    assert sum(result[0] == "duplicate" for result in outcomes.values()) == 1
    snapshot = _assert_invariants(coordinator)
    assert len(snapshot.pending_ids) == 1
    assert len(snapshot.states) == 1


def test_pending_cancellation_removes_fifo_and_unknown_id_is_harmless():
    coordinator = AdmissionCoordinator(capacity=1)
    first, second = coordinator.submit(), coordinator.submit()
    assert coordinator.cancel("unknown") is False
    assert coordinator.state_of("unknown") is None
    assert coordinator.cancellation_requested("unknown") is False
    assert coordinator.cancel(first) is True
    assert coordinator.state_of(first) is RequestState.CANCELLED
    assert coordinator.cancellation_requested(first) is True
    assert coordinator.snapshot().pending_ids == (second,)
    assert coordinator.snapshot().active_ids == frozenset()
    assert coordinator.cancel(first) is False
    assert coordinator.admit_next() == second
    _assert_invariants(coordinator)


def test_active_cancellation_keeps_capacity_until_executor_acknowledges_stop():
    coordinator = AdmissionCoordinator(capacity=1)
    active_id, pending_id = coordinator.submit(), coordinator.submit()
    assert coordinator.admit_next() == active_id

    assert coordinator.cancel(active_id) is True
    assert coordinator.cancellation_requested(active_id) is True
    assert coordinator.state_of(active_id) is RequestState.CANCELLED
    assert coordinator.snapshot().active_ids == frozenset({active_id})
    assert len(coordinator) == 1
    assert coordinator.admit_next() is None

    assert coordinator.acknowledge_stopped(active_id) is True
    assert coordinator.acknowledge_stopped(active_id) is False
    assert len(coordinator) == 0
    assert coordinator.admit_next() == pending_id
    _assert_invariants(coordinator)


def test_completion_and_failure_release_capacity_exactly_once():
    coordinator = AdmissionCoordinator(capacity=2)
    completed_id, failed_id, pending_id = (
        coordinator.submit(),
        coordinator.submit(),
        coordinator.submit(),
    )
    assert coordinator.admit_next() == completed_id
    assert coordinator.admit_next() == failed_id
    assert coordinator.complete(completed_id) is True
    assert coordinator.complete(completed_id) is False
    assert coordinator.fail(failed_id, {"error": "synthetic"}) is True
    assert coordinator.fail(failed_id, {"error": "duplicate"}) is False
    assert coordinator.state_of(completed_id) is RequestState.COMPLETED
    assert coordinator.state_of(failed_id) is RequestState.FAILED
    assert coordinator.admit_next() == pending_id
    assert len(coordinator) == 1
    _assert_invariants(coordinator)


def test_active_cancel_and_completion_race_has_one_lifecycle_winner():
    for _ in range(50):
        coordinator = AdmissionCoordinator(capacity=1)
        request_id, pending_id = coordinator.submit(), coordinator.submit()
        assert coordinator.admit_next() == request_id
        outcomes = _run_race(
            (
                "cancel",
                lambda coordinator=coordinator, request_id=request_id: (
                    coordinator.cancel(request_id)
                ),
            ),
            (
                "complete",
                lambda coordinator=coordinator, request_id=request_id: (
                    coordinator.complete(request_id)
                ),
            ),
        )

        if outcomes["complete"]:
            assert outcomes["cancel"] is False
            assert coordinator.state_of(request_id) is RequestState.COMPLETED
            assert coordinator.snapshot().active_ids == frozenset()
            assert coordinator.admit_next() == pending_id
        else:
            assert outcomes["cancel"] is True
            assert coordinator.state_of(request_id) is RequestState.CANCELLED
            assert coordinator.snapshot().active_ids == frozenset({request_id})
            assert coordinator.admit_next() is None
            assert coordinator.acknowledge_stopped(request_id) is True
            assert coordinator.admit_next() == pending_id
        _assert_invariants(coordinator)


def test_pending_cancellation_races_admission_without_losing_ownership():
    for _ in range(50):
        coordinator = AdmissionCoordinator(capacity=1)
        request_id = coordinator.submit()
        outcomes = _run_race(
            (
                "cancel",
                lambda coordinator=coordinator, request_id=request_id: (
                    coordinator.cancel(request_id)
                ),
            ),
            ("admit", coordinator.admit_next),
        )
        assert outcomes["cancel"] is True
        if outcomes["admit"] is None:
            assert coordinator.state_of(request_id) is RequestState.CANCELLED
            assert coordinator.snapshot().pending_ids == ()
            assert coordinator.snapshot().active_ids == frozenset()
        else:
            assert outcomes["admit"] == request_id
            assert coordinator.state_of(request_id) is RequestState.CANCELLED
            assert coordinator.snapshot().active_ids == frozenset({request_id})
            assert coordinator.acknowledge_stopped(request_id) is True
        _assert_invariants(coordinator)


def test_concurrent_admission_never_exceeds_active_capacity():
    capacity = 2
    coordinator = AdmissionCoordinator(capacity=capacity)
    submitted = [coordinator.submit() for _ in range(20)]
    results = _run_race(
        *((f"worker-{index}", coordinator.admit_next) for index in range(12))
    )

    admitted = [request_id for request_id in results.values() if request_id is not None]
    snapshot = _assert_invariants(coordinator)
    assert len(admitted) == capacity
    assert len(set(admitted)) == capacity
    assert snapshot.active_ids == frozenset(admitted)
    assert snapshot.pending_ids == tuple(submitted[capacity:])


def test_release_cycles_match_sequential_reference_oracle():
    coordinator = AdmissionCoordinator(capacity=2)
    oracle = Scheduler(capacity=2)

    def submit_and_match():
        request_id = coordinator.submit()
        assert oracle.enqueue(request_id) == request_id
        _assert_matches_oracle(coordinator, oracle)
        return request_id

    first, second, third, fourth, fifth = [submit_and_match() for _ in range(5)]

    for _ in range(2):
        assert coordinator.admit_next() == oracle.admit()
        _assert_matches_oracle(coordinator, oracle)
    assert coordinator.complete(first) is oracle.complete(first) is True
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.admit_next() == oracle.admit() == third
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.cancel(second) is oracle.cancel(second) is True
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.admit_next() is oracle.admit() is None
    assert (
        coordinator.acknowledge_stopped(second)
        is oracle.acknowledge_stopped(second)
        is True
    )
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.admit_next() == oracle.admit() == fourth
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.fail(third) is oracle.fail(third) is True
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.admit_next() == oracle.admit() == fifth
    _assert_matches_oracle(coordinator, oracle)
    assert coordinator.complete(fourth) is oracle.complete(fourth) is True
    assert coordinator.complete(fifth) is oracle.complete(fifth) is True
    _assert_matches_oracle(coordinator, oracle)


def test_coordinator_instances_are_isolated():
    first = AdmissionCoordinator(capacity=1)
    second = AdmissionCoordinator(capacity=1)
    first_id = first.submit()
    second_id = second.submit()

    assert first.admit_next() == first_id
    assert first.snapshot().active_ids == frozenset({first_id})
    assert second.snapshot().active_ids == frozenset()
    assert second.snapshot().pending_ids == (second_id,)
    assert second.admit_next() == second_id
    _assert_invariants(first)
    _assert_invariants(second)


def test_invalid_coordinator_ids_are_rejected():
    coordinator = AdmissionCoordinator(capacity=1)
    for request_id in (None, 123, [], True):
        with pytest.raises(TypeError):
            coordinator.cancel(request_id)
        with pytest.raises(TypeError):
            coordinator.complete(request_id)
    with pytest.raises(ValueError):
        coordinator.fail("")
    with pytest.raises(ValueError):
        coordinator.acknowledge_stopped("")
    with pytest.raises(TypeError):
        coordinator.submit(submission_key=[])
    with pytest.raises(ValueError):
        coordinator.submit(submission_key="")
