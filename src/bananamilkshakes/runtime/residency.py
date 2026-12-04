"""Thread-safe model residency and per-session lifecycle primitives."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class ResidencySnapshot:
    residency_id: str
    model_identity: int
    session_ids: tuple[str, ...]
    creating_sessions: int
    unloading: bool
    tokenizer_path: str | None

    @property
    def session_count(self) -> int:
        return len(self.session_ids)


class ResidencyEntry:
    """Private mutable registry record. Snapshot consumers never receive it."""

    __slots__ = (
        "creating_sessions",
        "model",
        "residency_id",
        "session_factory",
        "session_ids",
        "tokenizer_path",
        "unloading",
    )

    def __init__(
        self,
        model: object,
        residency_id: str,
        session_factory,
        tokenizer_path: str | None = None,
    ):
        self.model = model
        self.residency_id = residency_id
        self.session_factory = session_factory
        self.session_ids: set[str] = set()
        self.creating_sessions = 0
        self.unloading = False
        self.tokenizer_path = tokenizer_path


class ModelResidencyManager:
    """Instance-owned model registry with safe session lifecycle operations."""

    def __init__(self):
        self._entries: dict[str, ResidencyEntry] = {}
        self._sessions: dict[str, object] = {}
        self._sid_to_residency: dict[str, str] = {}
        self._closing_sessions: set[str] = set()
        self._lock = threading.RLock()

    @staticmethod
    def _new_identifier(prefix: str) -> str:
        return f"{prefix}-{uuid.uuid4()}"

    @staticmethod
    def _validate_identifier(identifier, prefix: str) -> None:
        if not isinstance(identifier, str) or not identifier.startswith(prefix + "-"):
            raise ValueError(f"Expected a full {prefix} UUID4 identifier")
        suffix = identifier[len(prefix) + 1 :]
        try:
            parsed = uuid.UUID(suffix)
        except (ValueError, AttributeError) as error:
            raise ValueError(f"Expected a full {prefix} UUID4 identifier") from error
        if parsed.version != 4 or str(parsed) != suffix:
            raise ValueError(f"Expected a full {prefix} UUID4 identifier")

    def register_model(self, model: object, *, session_factory) -> str:
        """Register a model and a required factory for independent sessions."""
        if model is None:
            raise ValueError("Model must not be None")
        if not callable(session_factory):
            raise TypeError("session_factory must be callable")
        with self._lock:
            if any(entry.model is model for entry in self._entries.values()):
                raise ValueError(f"Model {model!r} already registered (duplicate)")
            residency_id = self._new_identifier("res")
            while residency_id in self._entries:
                residency_id = self._new_identifier("res")
            self._entries[residency_id] = ResidencyEntry(
                model, residency_id, session_factory
            )
            return residency_id

    def create_session(self, residency_id: str) -> str:
        """Create a session for the exact registered model instance.

        The factory executes outside the registry lock. A creation reservation
        prevents a racing unload until the returned session is committed.
        Factory failure releases only the reservation, not the model entry.
        """
        self._validate_identifier(residency_id, "res")
        with self._lock:
            entry = self._entries.get(residency_id)
            if entry is None:
                raise KeyError(f"Unknown residency {residency_id}")
            if entry.unloading:
                raise RuntimeError(f"Residency {residency_id} is unloading")
            entry.creating_sessions += 1
            factory, model = entry.session_factory, entry.model

        try:
            session = factory(model)
            if session is None:
                raise TypeError("session_factory returned None")
        except BaseException:
            with self._lock:
                entry.creating_sessions -= 1
            raise

        with self._lock:
            current = self._entries.get(residency_id)
            if current is not entry or entry.unloading:
                entry.creating_sessions -= 1
                raise RuntimeError(
                    f"Residency {residency_id} changed during session creation"
                )
            try:
                session_id = self._new_identifier("session")
                while session_id in self._sessions:
                    session_id = self._new_identifier("session")
            except BaseException:
                entry.creating_sessions -= 1
                raise
            entry.creating_sessions -= 1
            entry.session_ids.add(session_id)
            self._sessions[session_id] = session
            self._sid_to_residency[session_id] = residency_id
            return session_id

    def get_session(self, session_id: str) -> object:
        self._validate_identifier(session_id, "session")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"Unknown session {session_id}")
            if session_id in self._closing_sessions:
                raise RuntimeError(f"Session {session_id} is closing")
            residency_id = self._sid_to_residency.get(session_id)
            entry = self._entries.get(residency_id)
            if entry is None or session_id not in entry.session_ids:
                raise RuntimeError(
                    f"Session {session_id} has inconsistent residency ownership"
                )
            return session

    def close_session(self, session_id: str) -> None:
        """Close one session; retain its registry ownership if close fails."""
        self._validate_identifier(session_id, "session")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"Unknown session {session_id}")
            if session_id in self._closing_sessions:
                raise RuntimeError(f"Session {session_id} is already closing")
            residency_id = self._sid_to_residency.get(session_id)
            entry = self._entries.get(residency_id)
            if entry is None or session_id not in entry.session_ids:
                raise RuntimeError(
                    f"Session {session_id} has inconsistent residency ownership"
                )
            self._closing_sessions.add(session_id)

        try:
            close = getattr(session, "close", None)
            if close is not None:
                if not callable(close):
                    raise TypeError("Session close attribute is not callable")
                close()
        except BaseException:
            with self._lock:
                self._closing_sessions.discard(session_id)
            raise

        with self._lock:
            if self._sessions.get(session_id) is not session:
                self._closing_sessions.discard(session_id)
                raise RuntimeError(
                    f"Session {session_id} ownership changed while closing"
                )
            if self._entries.get(residency_id) is not entry:
                self._closing_sessions.discard(session_id)
                raise RuntimeError(
                    f"Residency {residency_id} ownership changed while closing"
                )
            del self._sessions[session_id]
            del self._sid_to_residency[session_id]
            entry.session_ids.remove(session_id)
            self._closing_sessions.remove(session_id)

    def unload_model(self, residency_id: str) -> None:
        """Unload an idle model, invoking an optional close method outside the lock."""
        self._validate_identifier(residency_id, "res")
        with self._lock:
            entry = self._entries.get(residency_id)
            if entry is None:
                raise KeyError(f"Residency {residency_id} not found")
            if entry.unloading:
                raise RuntimeError(f"Residency {residency_id} is already unloading")
            if entry.session_ids or entry.creating_sessions:
                raise RuntimeError(
                    f"Cannot unload model for residency {residency_id} while sessions are open or being created"
                )
            entry.unloading = True
            model = entry.model

        try:
            close = getattr(model, "close", None)
            if close is not None:
                if not callable(close):
                    raise TypeError("Model close attribute is not callable")
                close()
        except BaseException:
            with self._lock:
                if self._entries.get(residency_id) is entry:
                    entry.unloading = False
            raise

        with self._lock:
            if self._entries.get(residency_id) is not entry:
                entry.unloading = False
                raise RuntimeError(
                    f"Residency {residency_id} ownership changed while unloading"
                )
            del self._entries[residency_id]

    def list_residencies(self) -> tuple[ResidencySnapshot, ...]:
        """Return a frozen, point-in-time snapshot of residency metadata."""
        with self._lock:
            return tuple(
                ResidencySnapshot(
                    residency_id=entry.residency_id,
                    model_identity=id(entry.model),
                    session_ids=tuple(sorted(entry.session_ids)),
                    creating_sessions=entry.creating_sessions,
                    unloading=entry.unloading,
                    tokenizer_path=entry.tokenizer_path,
                )
                for _, entry in sorted(self._entries.items())
            )

    def list_sessions(self, residency_id: str) -> tuple[str, ...]:
        """Return an immutable snapshot of one residency's owned sessions."""
        self._validate_identifier(residency_id, "res")
        with self._lock:
            entry = self._entries.get(residency_id)
            if entry is None:
                raise KeyError(f"Residency {residency_id} not found")
            return tuple(sorted(entry.session_ids))
