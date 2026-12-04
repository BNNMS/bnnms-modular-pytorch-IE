"""Standalone request lifecycle primitives."""

from __future__ import annotations

import threading
import uuid
from enum import StrEnum


class RequestState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class Request:
    """One request with a UUID4 identity and atomic legal state transitions."""

    def __init__(self):
        self._id = str(uuid.uuid4())
        self._state = RequestState.PENDING
        self._stop_event = threading.Event()
        self._result: dict = {}
        self._lock = threading.Lock()

    @property
    def id(self) -> str:
        return self._id

    @property
    def state(self) -> RequestState:
        with self._lock:
            return self._state

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self._state in (
                RequestState.COMPLETED,
                RequestState.CANCELLED,
                RequestState.FAILED,
            )

    def is_cancelled(self) -> bool:
        """Return whether cancellation, rather than completion/failure, won."""
        with self._lock:
            return self._state is RequestState.CANCELLED

    def start(self) -> bool:
        """Transition PENDING to RUNNING exactly once."""
        with self._lock:
            if self._state is not RequestState.PENDING:
                raise ValueError(f"Request {self.id!r} is not in PENDING state")
            self._state = RequestState.RUNNING
            return True

    def cancel(self) -> bool:
        """Cancel a pending/running request, idempotently."""
        with self._lock:
            if self._state is RequestState.CANCELLED:
                return True
            if self._state in (RequestState.COMPLETED, RequestState.FAILED):
                return False
            self._state = RequestState.CANCELLED
            self._stop_event.set()
            return True

    def complete(self) -> bool:
        """Transition RUNNING to COMPLETED without signalling cancellation."""
        with self._lock:
            if self._state is not RequestState.RUNNING:
                raise RuntimeError(
                    f"Cannot complete request {self.id!r} while {self._state.value}"
                )
            self._state = RequestState.COMPLETED
            return True

    def fail(self, info: dict | None = None) -> bool:
        """Transition RUNNING to FAILED without signalling cancellation."""
        with self._lock:
            if self._state is not RequestState.RUNNING:
                raise RuntimeError(
                    f"Cannot fail request {self.id!r} while {self._state.value}"
                )
            self._state = RequestState.FAILED
            self._result = {} if info is None else info
            return True

    def __repr__(self) -> str:
        with self._lock:
            return f"Request(id={self.id!r}, state={self._state})"
