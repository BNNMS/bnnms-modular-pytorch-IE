"""Qualification for active capacity and concurrent acquisition semantics."""

import queue
import threading

import pytest

from bananamilkshakes.runtime.active_requests import ActiveRequests


def _run_concurrently(worker_count, worker):
    start = threading.Barrier(worker_count + 1)
    errors = queue.Queue()
    results = [None] * worker_count

    def run(index):
        try:
            start.wait(timeout=3)
            results[index] = worker(index)
        except Exception as error:  # noqa: BLE001 - forward worker failures to the main test thread
            errors.put(error)

    threads = [
        threading.Thread(target=run, args=(index,)) for index in range(worker_count)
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
        raise AssertionError(f"worker threads did not finish: {alive}")
    if start_error is not None:
        raise start_error
    if not errors.empty():
        raise errors.get()
    return results


def test_init_requires_positive_integer_capacity_and_rejects_booleans():
    tracker = ActiveRequests(3)
    assert len(tracker) == 0
    for capacity in (0, -1, True, False, 2.5, "3", None):
        with pytest.raises(ValueError):
            ActiveRequests(capacity)


def test_try_acquire_and_release_validate_nonempty_string_ids():
    tracker = ActiveRequests(2)
    for request_id in (123, None, True, [], object()):
        with pytest.raises(TypeError):
            tracker.try_acquire(request_id)
        with pytest.raises(TypeError):
            tracker.release(request_id)
    for request_id in ("",):
        with pytest.raises(ValueError):
            tracker.try_acquire(request_id)
        with pytest.raises(ValueError):
            tracker.release(request_id)


def test_capacity_duplicate_acquisition_and_release():
    tracker = ActiveRequests(2)
    assert tracker.try_acquire("a") is True
    assert tracker.try_acquire("a") is False
    assert tracker.try_acquire("b") is True
    assert tracker.try_acquire("c") is False
    assert tracker.release("a") is True
    assert tracker.release("a") is False
    assert tracker.try_acquire("c") is True
    assert tracker.snapshot() == frozenset({"b", "c"})


def test_competing_distinct_acquisitions_capture_exact_success_count():
    capacity = 2
    tracker = ActiveRequests(capacity)

    def acquire_repeatedly(worker_id):
        return [tracker.try_acquire(f"request-{worker_id}") for _ in range(5)]

    results = _run_concurrently(3, acquire_repeatedly)
    successful = [
        f"request-{worker_id}"
        for worker_id, outcomes in enumerate(results)
        for outcome in outcomes
        if outcome
    ]

    assert all(len(outcomes) == 5 for outcomes in results)
    assert len(successful) == capacity
    assert len(set(successful)) == capacity
    assert tracker.snapshot() == frozenset(successful)
    assert len(tracker) == capacity


def test_competing_same_id_has_exactly_one_successful_acquisition():
    tracker = ActiveRequests(1)
    results = _run_concurrently(
        8, lambda _worker_id: [tracker.try_acquire("shared") for _ in range(6)]
    )
    outcomes = [outcome for worker_results in results for outcome in worker_results]

    assert len(outcomes) == 8 * 6
    assert sum(outcomes) == 1
    assert tracker.snapshot() == frozenset({"shared"})
    assert len(tracker) == 1


def test_release_and_reacquire_capacity():
    tracker = ActiveRequests(1)
    assert tracker.try_acquire("first") is True
    assert tracker.try_acquire("second") is False
    assert tracker.release("unknown") is False
    assert tracker.release("first") is True
    assert tracker.try_acquire("second") is True


def test_snapshot_is_immutable_and_independent_after_mutation():
    tracker = ActiveRequests(2)
    tracker.try_acquire("x")
    before = tracker.snapshot()
    tracker.release("x")
    after = tracker.snapshot()

    assert isinstance(before, frozenset)
    assert before == frozenset({"x"})
    assert after == frozenset()
    with pytest.raises(AttributeError):
        before.add("y")


def test_instances_have_independent_capacity_and_state():
    first = ActiveRequests(1)
    second = ActiveRequests(1)
    assert first.try_acquire("same") is True
    assert second.try_acquire("same") is True
    assert first.snapshot() == second.snapshot() == frozenset({"same"})
    first.release("same")
    assert first.snapshot() == frozenset()
    assert second.snapshot() == frozenset({"same"})
