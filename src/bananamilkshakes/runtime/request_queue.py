"""Thread-safe FIFO request queue for BananamilkShakes inference requests."""

import threading
from collections import deque


class RequestQueue:
    """A simple FIFO queue storing request ID strings.

    All public methods are synchronized with a single instance-owned lock.
    """

    def __init__(self):
        self._queue = deque()
        self._ids = set()
        self._lock = threading.Lock()

    def enqueue(self, request_id: str) -> None:
        """Append ``request_id`` to the end of the queue.

        Raises ValueError if ``request_id`` is empty or already present.
        """
        with self._lock:
            if not isinstance(request_id, str):
                raise TypeError("request_id must be a string")
            if request_id == "":
                raise ValueError("Empty IDs are not allowed")
            if request_id in self._ids:
                raise ValueError(f"Duplicate queued ID {request_id!r}")
            self._queue.append(request_id)
            self._ids.add(request_id)

    def dequeue(self) -> str | None:
        """Remove and return the oldest ID.

        Returns None if the queue is empty.
        """
        with self._lock:
            if not self._queue:
                return None
            item = self._queue.popleft()
            # The ID remains in _ids until explicitly removed via remove().
            return item

    def remove(self, request_id: str) -> bool:
        """Delete ``request_id`` from the queue.

        Returns True if the ID was present and removed, False otherwise.
        """
        with self._lock:
            if request_id not in self._ids:
                return False
            try:
                self._queue.remove(request_id)
            except ValueError:
                pass  # should not happen because id is tracked
            self._ids.discard(request_id)
            return True

    def snapshot(self) -> tuple[str, ...]:
        """Return an immutable tuple of the current queue contents in FIFO order."""
        with self._lock:
            return tuple(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)
