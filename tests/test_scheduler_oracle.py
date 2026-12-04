"""Sequential oracle for explicit FIFO admission and execution-capacity release."""

import pytest

from bananamilkshakes.runtime.requests import RequestState


class Scheduler:
    """Single-threaded reference model for the admission coordinator.

    ``pending`` preserves FIFO order. ``active`` owns physical execution slots.
    An active cancellation changes request state but stays in ``active`` and
    ``cancelling`` until ``acknowledge_stopped`` confirms execution has ended.
    Terminal request IDs remain in ``states`` so they cannot be readmitted.
    """

    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.pending: list[str] = []
        self.active: set[str] = set()
        self.cancelling: set[str] = set()
        self.states: dict[str, RequestState] = {}

    @staticmethod
    def _validate_id(request_id: str) -> None:
        if not isinstance(request_id, str):
            raise TypeError("request_id must be a string")
        if request_id == "":
            raise ValueError("request_id must not be empty")

    def enqueue(self, request_id: str) -> str | None:
        """Append a new request unless its ID was already submitted."""
        self._validate_id(request_id)
        if request_id in self.states:
            return None
        self.pending.append(request_id)
        self.states[request_id] = RequestState.PENDING
        self.assert_invariants()
        return request_id

    def admit(self) -> str | None:
        """Explicitly admit the oldest pending request if capacity is free."""
        if not self.pending or len(self.active) >= self.capacity:
            return None
        request_id = self.pending.pop(0)
        if request_id in self.active:
            raise AssertionError("pending and active IDs overlap")
        self.active.add(request_id)
        self.states[request_id] = RequestState.RUNNING
        self.assert_invariants()
        return request_id

    def complete(self, request_id: str) -> bool:
        """Complete running work and release its capacity exactly once."""
        if request_id not in self.active or request_id in self.cancelling:
            return False
        if self.states.get(request_id) is not RequestState.RUNNING:
            return False
        self.active.remove(request_id)
        self.states[request_id] = RequestState.COMPLETED
        self.assert_invariants()
        return True

    def fail(self, request_id: str) -> bool:
        """Fail running work and release its capacity exactly once."""
        if request_id not in self.active or request_id in self.cancelling:
            return False
        if self.states.get(request_id) is not RequestState.RUNNING:
            return False
        self.active.remove(request_id)
        self.states[request_id] = RequestState.FAILED
        self.assert_invariants()
        return True

    def cancel(self, request_id: str) -> bool:
        """Cancel pending work immediately, but retain active execution slots."""
        state = self.states.get(request_id)
        if state is RequestState.PENDING:
            self.pending.remove(request_id)
            self.states[request_id] = RequestState.CANCELLED
            self.assert_invariants()
            return True
        if request_id in self.cancelling:
            return True
        if state is RequestState.RUNNING and request_id in self.active:
            self.cancelling.add(request_id)
            self.states[request_id] = RequestState.CANCELLED
            self.assert_invariants()
            return True
        return False

    def acknowledge_stopped(self, request_id: str) -> bool:
        """Release capacity only after a cancelled worker has stopped."""
        if request_id not in self.cancelling:
            return False
        self.cancelling.remove(request_id)
        self.active.remove(request_id)
        self.assert_invariants()
        return True

    def assert_invariants(self) -> None:
        pending = set(self.pending)
        assert len(pending) == len(self.pending)
        assert pending.isdisjoint(self.active)
        assert self.cancelling <= self.active
        assert len(self.active) <= self.capacity
        assert all(self.states[item] is RequestState.PENDING for item in pending)
        for request_id in self.active:
            expected = (
                RequestState.CANCELLED
                if request_id in self.cancelling
                else RequestState.RUNNING
            )
            assert self.states[request_id] is expected
        assert set(self.states) >= pending | self.active


def test_capacity_validation_rejects_nonpositive_and_booleans():
    for capacity in (0, -1, True, False, 2.5, "2", None):
        with pytest.raises(ValueError):
            Scheduler(capacity)


def test_invalid_ids_raise_consistent_input_errors():
    scheduler = Scheduler(capacity=1)
    for request_id in (None, 123, [], True):
        with pytest.raises(TypeError):
            scheduler.enqueue(request_id)
    with pytest.raises(ValueError):
        scheduler.enqueue("")
    assert scheduler.pending == []
    assert scheduler.active == set()


def test_pending_is_unbounded_by_active_capacity_and_admission_is_explicit():
    scheduler = Scheduler(capacity=1)
    for request_id in ("A", "B", "C"):
        assert scheduler.enqueue(request_id) == request_id
    assert scheduler.pending == ["A", "B", "C"]
    assert scheduler.active == set()
    assert scheduler.admit() == "A"
    assert scheduler.pending == ["B", "C"]
    assert scheduler.active == {"A"}
    assert scheduler.admit() is None
    scheduler.assert_invariants()


def test_duplicate_pending_active_and_terminal_ids_are_rejected():
    scheduler = Scheduler(capacity=2)
    assert scheduler.enqueue("A") == "A"
    assert scheduler.enqueue("A") is None
    assert scheduler.admit() == "A"
    assert scheduler.enqueue("A") is None
    assert scheduler.complete("A") is True
    assert scheduler.enqueue("A") is None
    scheduler.assert_invariants()


def test_pending_cancel_removes_fifo_item_without_consuming_capacity():
    scheduler = Scheduler(capacity=1)
    scheduler.enqueue("A")
    scheduler.enqueue("B")
    assert scheduler.cancel("A") is True
    assert scheduler.pending == ["B"]
    assert scheduler.active == set()
    assert scheduler.states["A"] is RequestState.CANCELLED
    assert scheduler.admit() == "B"
    assert scheduler.cancel("B") is True
    assert scheduler.active == {"B"}
    assert scheduler.acknowledge_stopped("B") is True
    assert scheduler.active == set()
    scheduler.assert_invariants()


def test_active_cancel_retains_capacity_until_execution_acknowledgement():
    scheduler = Scheduler(capacity=1)
    scheduler.enqueue("A")
    scheduler.enqueue("B")
    assert scheduler.admit() == "A"
    assert scheduler.cancel("A") is True
    assert scheduler.cancel("A") is True
    assert scheduler.states["A"] is RequestState.CANCELLED
    assert scheduler.active == {"A"}
    assert scheduler.admit() is None
    assert scheduler.acknowledge_stopped("A") is True
    assert scheduler.acknowledge_stopped("A") is False
    assert scheduler.active == set()
    assert scheduler.admit() == "B"
    scheduler.assert_invariants()


def test_completion_and_failure_release_capacity_once():
    scheduler = Scheduler(capacity=2)
    for request_id in ("A", "B", "C"):
        scheduler.enqueue(request_id)
    assert scheduler.admit() == "A"
    assert scheduler.admit() == "B"
    assert scheduler.complete("A") is True
    assert scheduler.complete("A") is False
    assert scheduler.admit() == "C"
    assert scheduler.fail("B") is True
    assert scheduler.fail("B") is False
    assert scheduler.active == {"C"}
    assert scheduler.states["B"] is RequestState.FAILED
    scheduler.assert_invariants()


def test_fifo_progresses_through_multiple_capacity_release_cycles():
    scheduler = Scheduler(capacity=2)
    for request_id in ("A", "B", "C", "D", "E"):
        scheduler.enqueue(request_id)
    assert scheduler.admit() == "A"
    assert scheduler.admit() == "B"
    assert scheduler.complete("A") is True
    assert scheduler.admit() == "C"
    assert scheduler.cancel("B") is True
    assert scheduler.pending == ["D", "E"]
    assert scheduler.admit() is None
    assert scheduler.acknowledge_stopped("B") is True
    assert scheduler.admit() == "D"
    assert scheduler.fail("C") is True
    assert scheduler.admit() == "E"
    assert scheduler.complete("D") is True
    assert scheduler.complete("E") is True
    assert scheduler.active == set()
    assert scheduler.pending == []
    scheduler.assert_invariants()


def test_unknown_id_operations_leave_invariants_unchanged():
    scheduler = Scheduler(capacity=1)
    for operation in (
        scheduler.complete,
        scheduler.fail,
        scheduler.cancel,
        scheduler.acknowledge_stopped,
    ):
        assert operation("unknown") is False
    assert scheduler.enqueue("known") == "known"
    assert scheduler.pending == ["known"]
    assert scheduler.active == set()
    scheduler.assert_invariants()


def test_independent_scheduler_instances_do_not_share_state():
    first = Scheduler(capacity=1)
    second = Scheduler(capacity=1)
    first.enqueue("same")
    second.enqueue("same")
    assert first.admit() == "same"
    assert first.active == {"same"}
    assert second.active == set()
    assert second.pending == ["same"]
    first.assert_invariants()
    second.assert_invariants()
