"""Atomic admission across request lifecycle, FIFO pending, and active capacity.

Locking contract
----------------
Every public operation first takes the coordinator's instance-owned lock. It
then invokes at most one primitive method at a time. A primitive's own lock is
released before the next primitive is called, so the only nested lock order is
``coordinator -> one primitive``. The RequestQueue, ActiveRequests, and Request
objects are private and must not be mutated outside this coordinator. No user
callback, model execution, or executor callback runs under any coordinator
lock.

Lifecycle contract
------------------
``submit`` creates a coordinator-owned PENDING Request and queues its UUID4 ID.
An optional idempotency key is reserved for the coordinator lifetime and rejects
retries without allowing callers to choose Request UUIDs.
``admit_next`` explicitly admits the FIFO head, reserves active capacity, and
transitions it to RUNNING. Pending cancellation removes the FIFO entry and is
terminal immediately. Active cancellation signals the Request but keeps its
ActiveRequests reservation and duplicate-ID reservation until
``acknowledge_stopped``. Completion and failure transition RUNNING requests to
terminal states and release both reservations exactly once. If cancellation
wins a race with completion/failure, the request stays CANCELLED and the
executor must acknowledge that it stopped before its slot is released.

The coordinator returns IDs and immutable snapshots, never mutable Request or
primitive instances. Pending queue length is unbounded by active capacity.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .active_requests import ActiveRequests
from .request_queue import RequestQueue
from .requests import Request, RequestState


@dataclass(frozen=True)
class AdmissionSnapshot:
    """Immutable point-in-time view of admission ownership and request states."""

    pending_ids: tuple[str, ...]
    active_ids: frozenset[str]
    states: Mapping[str, RequestState]


class AdmissionCoordinator:
    """Coordinate pending FIFO, request states, and physical execution slots.

    Request IDs are generated internally by ``Request``. Submission rejects a
    UUID collision rather than aliasing a still-known or terminal request.
    Executors learn cancellation through ``cancellation_requested`` and must
    call ``acknowledge_stopped`` after cancelled work has actually ended.
    """

    def __init__(self, capacity: int):
        self._active = ActiveRequests(capacity)
        self._capacity = capacity
        self._pending = RequestQueue()
        self._requests: dict[str, Request] = {}
        self._submission_keys: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def submit(self, *, submission_key: str | None = None) -> str:
        """Create a PENDING request, optionally deduplicated by a caller key."""
        if submission_key is not None:
            self._validate_request_id(submission_key)
        request = Request()
        request_id = request.id
        with self._lock:
            if submission_key is not None and submission_key in self._submission_keys:
                raise ValueError(f"Duplicate submission key {submission_key!r}")
            if request_id in self._requests:
                raise ValueError(f"Duplicate request ID {request_id!r}")
            self._pending.enqueue(request_id)
            try:
                self._requests[request_id] = request
                if submission_key is not None:
                    self._submission_keys[submission_key] = request_id
            except BaseException:
                self._requests.pop(request_id, None)
                if submission_key is not None:
                    self._submission_keys.pop(submission_key, None)
                self._pending.remove(request_id)
                raise
            return request_id

    def admit_next(self) -> str | None:
        """Explicitly admit the oldest pending request if a slot is available."""
        with self._lock:
            pending_ids = self._pending.snapshot()
            if not pending_ids or len(self._active) >= self._capacity:
                return None

            request_id = pending_ids[0]
            request = self._requests.get(request_id)
            if request is None or request.state is not RequestState.PENDING:
                raise RuntimeError("Pending queue and request lifecycle disagree")
            if not self._active.try_acquire(request_id):
                raise RuntimeError("Active capacity disagrees with pending ownership")
            try:
                request.start()
            except BaseException:
                self._active.release(request_id)
                raise

            dequeued_id = self._pending.dequeue()
            if dequeued_id != request_id:
                raise RuntimeError("FIFO head changed while coordinator lock was held")
            return request_id

    @staticmethod
    def _validate_request_id(request_id: str) -> None:
        if not isinstance(request_id, str):
            raise TypeError("request_id must be a string")
        if request_id == "":
            raise ValueError("request_id must not be empty")

    def cancel(self, request_id: str) -> bool:
        """Cancel pending work or signal active work without freeing its slot."""
        self._validate_request_id(request_id)
        with self._lock:
            request = self._requests.get(request_id)
            if request is None:
                return False

            state = request.state
            if state is RequestState.PENDING:
                if not request.cancel():
                    raise RuntimeError("Pending request could not be cancelled")
                if not self._pending.remove(request_id):
                    raise RuntimeError("Pending request was missing from its FIFO")
                return True

            if state is RequestState.RUNNING:
                return request.cancel()

            if state is RequestState.CANCELLED:
                return request_id in self._active.snapshot()
            return False

    def complete(self, request_id: str) -> bool:
        """Complete running work and release its slot exactly once."""
        self._validate_request_id(request_id)
        with self._lock:
            request = self._requests.get(request_id)
            if (
                request is None
                or request.state is not RequestState.RUNNING
                or request_id not in self._active.snapshot()
            ):
                return False
            request.complete()
            self._release_active_locked(request_id)
            return True

    def fail(self, request_id: str, info: dict | None = None) -> bool:
        """Fail running work and release its slot exactly once."""
        self._validate_request_id(request_id)
        with self._lock:
            request = self._requests.get(request_id)
            if (
                request is None
                or request.state is not RequestState.RUNNING
                or request_id not in self._active.snapshot()
            ):
                return False
            request.fail(info)
            self._release_active_locked(request_id)
            return True

    def acknowledge_stopped(self, request_id: str) -> bool:
        """Acknowledge actual executor shutdown after active cancellation.

        The active slot remains occupied until this acknowledgement. Repeated
        or unknown acknowledgements are harmless and return False.
        """
        self._validate_request_id(request_id)
        with self._lock:
            request = self._requests.get(request_id)
            if (
                request is None
                or request.state is not RequestState.CANCELLED
                or request_id not in self._active.snapshot()
            ):
                return False
            self._release_active_locked(request_id)
            return True

    def cancellation_requested(self, request_id: str) -> bool:
        """Read the cancellation decision without exposing the mutable Event."""
        self._validate_request_id(request_id)
        with self._lock:
            request = self._requests.get(request_id)
            return request.is_cancelled() if request is not None else False

    def state_of(self, request_id: str) -> RequestState | None:
        """Return a request's lifecycle state, or None for an unknown ID."""
        self._validate_request_id(request_id)
        with self._lock:
            request = self._requests.get(request_id)
            return request.state if request is not None else None

    def snapshot(self) -> AdmissionSnapshot:
        """Return immutable pending, active, and lifecycle snapshots."""
        with self._lock:
            states = {
                request_id: request.state
                for request_id, request in self._requests.items()
            }
            return AdmissionSnapshot(
                pending_ids=self._pending.snapshot(),
                active_ids=self._active.snapshot(),
                states=MappingProxyType(states),
            )

    def _release_active_locked(self, request_id: str) -> None:
        """Release capacity and duplicate-ID reservation after terminal work."""
        if not self._active.release(request_id):
            raise RuntimeError("Active request capacity was already released")
        if not self._pending.remove(request_id):
            raise RuntimeError("Request ID reservation was missing at completion")

    def __len__(self) -> int:
        """Return active execution count, not pending submission count."""
        with self._lock:
            return len(self._active)
