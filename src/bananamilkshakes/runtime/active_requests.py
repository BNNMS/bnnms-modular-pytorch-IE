"""Active request capacity tracker.

This module provides the ``ActiveRequests`` class which tracks which request IDs are currently active,
respecting a given maximum capacity. All public operations use a single instance‑owned lock.
"""

import threading


class ActiveRequests:
    """Tracks active request IDs with a fixed capacity.

    Parameters
    ----------
    capacity : int
        Maximum number of distinct request IDs that can be simultaneously active.
        Must be a positive integer (bool is not allowed). ``ValueError`` is raised for non‑positive values or booleans.
    """

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("Capacity must be a positive integer")
        self._capacity = capacity
        self._active_ids: set[str] = set()
        self._lock = threading.Lock()

    def try_acquire(self, request_id: str) -> bool:
        """Attempt to acquire ``request_id``.

        Returns True and adds the ID if there is free capacity and the ID is not already active.
        Returns False if the ID is already active or the queue is at capacity.

        Parameters
        ----------
        request_id : str
            The identifier for the request. Must be a non‑empty string; otherwise ``ValueError`` is raised.

        Raises
        ------
        TypeError
            If ``request_id`` is not a string.
        ValueError
            If ``request_id`` is empty.
        """
        with self._lock:
            if not isinstance(request_id, str):
                raise TypeError("request_id must be a string")
            if request_id == "":
                raise ValueError("Empty IDs are not allowed")
            if request_id in self._active_ids:
                return False
            if len(self._active_ids) >= self._capacity:
                return False
            self._active_ids.add(request_id)
            return True

    def release(self, request_id: str) -> bool:
        """Remove ``request_id`` from the active set.

        Returns True if an active ID was removed; False otherwise.
        """
        with self._lock:
            if not isinstance(request_id, str):
                raise TypeError("request_id must be a string")
            if request_id == "":
                raise ValueError("Empty IDs are not allowed")
            if request_id not in self._active_ids:
                return False
            self._active_ids.remove(request_id)
            return True

    def snapshot(self) -> frozenset[str]:
        """Return a frozen set of the currently active IDs.

        Returns an immutable view of the internal ``_active_ids``.
        """
        with self._lock:
            return frozenset(self._active_ids)

    def __len__(self) -> int:
        """Return the number of currently active request IDs."""
        with self._lock:
            return len(self._active_ids)
