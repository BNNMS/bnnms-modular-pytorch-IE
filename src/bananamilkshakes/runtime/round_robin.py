"""Round-robin request selector."""

import threading
from collections import deque


class RoundRobin:
    """Round-robin storage for request IDs.

    Methods use a single instance-owned lock.
    """

    def __init__(self):
        self._rotation = deque()
        self._lock = threading.Lock()

    def add(self, request_id: str) -> None:
        """Append ``request_id`` to the end of the rotation.

        Raises
        ------
        TypeError
            If ``request_id`` is not a string.
        ValueError
            If ``request_id`` is empty or already exists in the rotation.
        """
        with self._lock:
            if not isinstance(request_id, str):
                raise TypeError("request_id must be a string")
            if request_id == "":
                raise ValueError("Empty IDs are not allowed")
            if request_id in self._rotation:
                raise ValueError(f"Duplicate ID {request_id!r}")
            self._rotation.append(request_id)

    def remove(self, request_id: str) -> bool:
        """Remove ``request_id`` from the rotation.

        Returns True if the ID was present and removed; False otherwise.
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
            try:
                self._rotation.remove(request_id)
                return True
            except ValueError:
                return False

    def select(self, limit: int) -> tuple[str, ...]:
        """Select up to ``limit`` distinct IDs from the front of the rotation.

        The selected IDs are returned in selection order and moved to the end of the rotation.
        Raises
        ------
        ValueError
            If ``limit`` is negative, non-integer, or a boolean.
        """
        with self._lock:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
                raise ValueError("Limit must be a non-negative integer")
            if limit == 0:
                return ()
            selected = []
            for _ in range(limit):
                if self._rotation:
                    item = self._rotation.popleft()
                    selected.append(item)
                else:
                    break
            for item in selected:
                self._rotation.append(item)
            return tuple(selected)

    def snapshot(self) -> tuple[str, ...]:
        """Return the current rotation order as an immutable tuple.

        Returns a tuple of all IDs currently in ``self._rotation``.
        """
        with self._lock:
            return tuple(self._rotation)
