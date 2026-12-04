"""Concurrency and ownership qualification for ModelResidencyManager."""

import threading
import uuid
from dataclasses import FrozenInstanceError

import pytest

from bananamilkshakes.runtime.residency import ModelResidencyManager


class FakeModel:
    def __init__(self, *, close=None):
        self.close_callback = close
        self.close_calls = 0

    def close(self):
        self.close_calls += 1
        if self.close_callback is not None:
            self.close_callback()


class FakeSession:
    def __init__(self, model, *, close=None):
        self.model = model
        self.close_callback = close
        self.close_calls = 0

    def close(self):
        self.close_calls += 1
        if self.close_callback is not None:
            self.close_callback()


def uuid4_suffix(identifier, prefix):
    assert identifier.startswith(prefix + "-")
    suffix = identifier[len(prefix) + 1 :]
    parsed = uuid.UUID(suffix)
    assert parsed.version == 4
    assert str(parsed) == suffix
    return parsed


def test_register_and_create_returns_full_uuids_and_exact_shared_model():
    manager = ModelResidencyManager()
    model = FakeModel()
    factory_models = []

    def factory(received_model):
        factory_models.append(received_model)
        return FakeSession(received_model)

    residency_id = manager.register_model(model, session_factory=factory)
    uuid4_suffix(residency_id, "res")
    session_a = manager.create_session(residency_id)
    session_b = manager.create_session(residency_id)
    uuid4_suffix(session_a, "session")
    uuid4_suffix(session_b, "session")
    assert session_a != session_b
    assert factory_models == [model, model]
    assert manager.get_session(session_a).model is model
    assert manager.get_session(session_b).model is model
    assert manager.list_sessions(residency_id) == tuple(sorted((session_a, session_b)))


def test_registration_requires_factory_and_duplicate_identity_check_is_atomic():
    manager = ModelResidencyManager()
    model = FakeModel()
    with pytest.raises(TypeError):
        manager.register_model(model)
    manager.register_model(model, session_factory=FakeSession)
    with pytest.raises(ValueError, match="already registered"):
        manager.register_model(model, session_factory=FakeSession)

    concurrent_manager = ModelResidencyManager()
    shared_model = FakeModel()
    gate = threading.Barrier(3)
    results = []

    def register():
        gate.wait()
        try:
            results.append(
                (
                    "registered",
                    concurrent_manager.register_model(
                        shared_model, session_factory=FakeSession
                    ),
                )
            )
        except ValueError:
            results.append(("duplicate", None))

    threads = [threading.Thread(target=register) for _ in range(2)]
    for thread in threads:
        thread.start()
    gate.wait()
    for thread in threads:
        thread.join(timeout=2)
    assert all(not thread.is_alive() for thread in threads)
    assert sorted(kind for kind, _ in results) == ["duplicate", "registered"]
    assert len(concurrent_manager.list_residencies()) == 1


def test_factory_runs_outside_lock_and_unload_rejects_in_progress_creation():
    manager = ModelResidencyManager()
    model = FakeModel()
    factory_started = threading.Event()
    release_factory = threading.Event()
    create_results = []

    def blocking_factory(received_model):
        assert received_model is model
        factory_started.set()
        assert release_factory.wait(timeout=3)
        return FakeSession(received_model)

    residency_id = manager.register_model(model, session_factory=blocking_factory)
    creator = threading.Thread(
        target=lambda: create_results.append(manager.create_session(residency_id))
    )
    creator.start()
    assert factory_started.wait(timeout=2)

    snapshot_done = threading.Event()
    snapshots = []
    reader = threading.Thread(
        target=lambda: (
            snapshots.append(manager.list_residencies()),
            snapshot_done.set(),
        )
    )
    reader.start()
    assert snapshot_done.wait(timeout=1), "factory ran while holding the registry lock"
    with pytest.raises(RuntimeError, match="being created"):
        manager.unload_model(residency_id)
    assert len(snapshots[0]) == 1
    assert snapshots[0][0].creating_sessions == 1

    release_factory.set()
    creator.join(timeout=2)
    reader.join(timeout=2)
    assert not creator.is_alive() and not reader.is_alive()
    assert len(create_results) == 1
    session_id = create_results[0]
    assert manager.get_session(session_id).model is model
    manager.close_session(session_id)
    manager.unload_model(residency_id)


def test_failed_factory_retains_registration_and_can_be_retried():
    manager = ModelResidencyManager()
    model = FakeModel()
    fail = True

    def factory(received_model):
        nonlocal fail
        assert received_model is model
        if fail:
            raise ValueError("factory failure")
        return FakeSession(received_model)

    residency_id = manager.register_model(model, session_factory=factory)
    with pytest.raises(ValueError, match="factory failure"):
        manager.create_session(residency_id)
    snapshots = manager.list_residencies()
    assert len(snapshots) == 1
    assert snapshots[0].residency_id == residency_id
    assert snapshots[0].creating_sessions == 0
    assert manager.list_sessions(residency_id) == ()
    with pytest.raises(ValueError, match="already registered"):
        manager.register_model(model, session_factory=FakeSession)

    fail = False
    session_id = manager.create_session(residency_id)
    assert manager.get_session(session_id).model is model
    manager.close_session(session_id)
    manager.unload_model(residency_id)


def test_close_unload_lifecycle_and_independent_sessions():
    manager = ModelResidencyManager()
    model = FakeModel()
    residency_id = manager.register_model(model, session_factory=FakeSession)
    session_a = manager.create_session(residency_id)
    session_b = manager.create_session(residency_id)
    instance_a, instance_b = (
        manager.get_session(session_a),
        manager.get_session(session_b),
    )
    assert instance_a is not instance_b
    assert instance_a.model is instance_b.model is model
    with pytest.raises(RuntimeError, match="sessions are open"):
        manager.unload_model(residency_id)

    manager.close_session(session_a)
    assert instance_a.close_calls == 1
    assert manager.list_sessions(residency_id) == (session_b,)
    assert manager.get_session(session_b) is instance_b
    manager.close_session(session_b)
    assert instance_b.close_calls == 1
    assert manager.list_sessions(residency_id) == ()
    manager.unload_model(residency_id)
    assert model.close_calls == 1
    assert manager.list_residencies() == ()


def test_failed_session_close_retains_ownership_and_retry_succeeds():
    manager = ModelResidencyManager()
    fail = True

    def close():
        nonlocal fail
        if fail:
            raise RuntimeError("close failed")

    model = FakeModel()
    residency_id = manager.register_model(
        model, session_factory=lambda current: FakeSession(current, close=close)
    )
    session_id = manager.create_session(residency_id)
    session = manager.get_session(session_id)
    with pytest.raises(RuntimeError, match="close failed"):
        manager.close_session(session_id)
    assert manager.get_session(session_id) is session
    assert manager.list_sessions(residency_id) == (session_id,)
    with pytest.raises(RuntimeError, match="sessions are open"):
        manager.unload_model(residency_id)

    fail = False
    manager.close_session(session_id)
    assert manager.list_sessions(residency_id) == ()
    manager.unload_model(residency_id)


def test_close_callback_runs_outside_lock_and_keeps_session_owned_while_closing():
    manager = ModelResidencyManager()
    entered = threading.Event()
    release = threading.Event()
    model = FakeModel()

    def blocking_close():
        entered.set()
        assert release.wait(timeout=3)

    residency_id = manager.register_model(
        model,
        session_factory=lambda current: FakeSession(current, close=blocking_close),
    )
    session_id = manager.create_session(residency_id)
    errors = []

    def close_session():
        try:
            manager.close_session(session_id)
        except (RuntimeError, TypeError) as error:  # surfaced in the parent thread
            errors.append(error)

    closer = threading.Thread(target=close_session)
    closer.start()
    assert entered.wait(timeout=2)
    assert manager.list_sessions(residency_id) == (session_id,)
    with pytest.raises(RuntimeError, match="closing"):
        manager.get_session(session_id)
    with pytest.raises(RuntimeError, match="sessions are open"):
        manager.unload_model(residency_id)
    release.set()
    closer.join(timeout=2)
    assert not closer.is_alive()
    assert errors == []
    manager.unload_model(residency_id)


def test_failed_model_close_keeps_residency_registered():
    fail = True

    def close_model():
        nonlocal fail
        if fail:
            raise RuntimeError("model close failed")

    manager = ModelResidencyManager()
    model = FakeModel(close=close_model)
    residency_id = manager.register_model(model, session_factory=FakeSession)
    with pytest.raises(RuntimeError, match="model close failed"):
        manager.unload_model(residency_id)
    (snapshot,) = manager.list_residencies()
    assert snapshot.residency_id == residency_id
    assert snapshot.unloading is False

    fail = False
    manager.unload_model(residency_id)
    assert manager.list_residencies() == ()


def test_registry_snapshots_are_immutable_copies_and_ids_are_validated():
    manager = ModelResidencyManager()
    model = FakeModel()
    residency_id = manager.register_model(model, session_factory=FakeSession)
    session_id = manager.create_session(residency_id)
    (snapshot,) = manager.list_residencies()
    assert snapshot.model_identity == id(model)
    assert snapshot.session_ids == (session_id,)
    assert snapshot.session_count == 1
    with pytest.raises(FrozenInstanceError):
        snapshot.unloading = True
    assert isinstance(manager.list_sessions(residency_id), tuple)
    with pytest.raises(ValueError, match="full session UUID4"):
        manager.get_session("session-12345678")
    with pytest.raises(KeyError):
        manager.get_session(f"session-{uuid.uuid4()}")
    old_snapshot = snapshot
    manager.close_session(session_id)
    assert old_snapshot.session_ids == (session_id,)
    assert manager.list_residencies()[0].session_ids == ()


def test_create_unload_race_does_not_orphan_session_or_remove_residency():
    manager = ModelResidencyManager()
    entered = threading.Event()
    release = threading.Event()
    model = FakeModel()

    def blocking_factory(current):
        entered.set()
        assert release.wait(timeout=3)
        return FakeSession(current)

    residency_id = manager.register_model(model, session_factory=blocking_factory)
    result = []
    creator = threading.Thread(
        target=lambda: result.append(manager.create_session(residency_id))
    )
    creator.start()
    assert entered.wait(timeout=2)
    with pytest.raises(RuntimeError, match="being created"):
        manager.unload_model(residency_id)
    release.set()
    creator.join(timeout=2)
    assert not creator.is_alive()
    assert len(result) == 1
    assert manager.get_session(result[0]).model is model
    manager.close_session(result[0])
    manager.unload_model(residency_id)


def test_invalid_unknown_ids_are_distinguished():
    manager = ModelResidencyManager()
    with pytest.raises(ValueError, match="res UUID4"):
        manager.create_session("not-a-residency")
    with pytest.raises(KeyError):
        manager.create_session(f"res-{uuid.uuid4()}")
    with pytest.raises(ValueError, match="session UUID4"):
        manager.get_session("session-not-a-session")
    with pytest.raises(KeyError):
        manager.get_session(f"session-{uuid.uuid4()}")
