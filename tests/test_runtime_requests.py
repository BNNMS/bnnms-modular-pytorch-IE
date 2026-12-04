"""Qualification for the request UUID and atomic state-transition contract."""

import threading
import uuid

import pytest

from bananamilkshakes.runtime import requests as requests_module
from bananamilkshakes.runtime.requests import Request, RequestState


def test_request_generates_a_full_read_only_uuid4_id():
    request = Request()
    parsed = uuid.UUID(request.id)
    assert parsed.version == 4
    assert str(parsed) == request.id
    with pytest.raises(AttributeError):
        request.id = str(uuid.uuid4())
    with pytest.raises(AttributeError):
        request.state = RequestState.FAILED
    assert not hasattr(request, "transition")


def test_start_is_only_valid_from_pending():
    request = Request()
    assert request.state is RequestState.PENDING
    assert not request.is_terminal
    assert request.start() is True
    assert request.state is RequestState.RUNNING
    assert not request._stop_event.is_set()
    with pytest.raises(ValueError, match="not in PENDING"):
        request.start()


def test_cancel_pending_and_running_is_idempotent_and_signals_once(monkeypatch):
    class CountingEvent(threading.Event):
        def __init__(self):
            super().__init__()
            self.set_calls = 0

        def set(self):
            self.set_calls += 1
            super().set()

    monkeypatch.setattr(requests_module.threading, "Event", CountingEvent)
    pending = Request()
    event = pending._stop_event
    assert pending.cancel() is True
    assert pending.state is RequestState.CANCELLED
    assert pending.is_cancelled() is True
    assert event.is_set() and event.set_calls == 1
    assert pending.cancel() is True
    assert pending.state is RequestState.CANCELLED
    assert event.is_set() and event.set_calls == 1

    running = Request()
    running.start()
    assert running.cancel() is True
    assert running.is_cancelled() is True
    assert running._stop_event.is_set()


def test_complete_does_not_signal_cancel_and_terminal_states_are_immutable():
    request = Request()
    with pytest.raises(RuntimeError, match="Cannot complete"):
        request.complete()
    assert request.state is RequestState.PENDING
    request.start()
    assert request.complete() is True
    assert request.state is RequestState.COMPLETED
    assert not request._stop_event.is_set()
    assert request.is_cancelled() is False
    assert request.cancel() is False
    assert request.state is RequestState.COMPLETED
    assert not request._stop_event.is_set()
    with pytest.raises(RuntimeError, match="Cannot complete"):
        request.complete()
    with pytest.raises(RuntimeError, match="Cannot fail"):
        request.fail({"error": "late"})
    assert request.state is RequestState.COMPLETED


def test_fail_does_not_signal_cancel_and_cancel_after_failure_is_false():
    request = Request()
    request.start()
    details = {"error": "synthetic"}
    assert request.fail(details) is True
    assert request.state is RequestState.FAILED
    assert request._result is details
    assert not request._stop_event.is_set()
    assert request.is_cancelled() is False
    assert request.cancel() is False
    assert request.state is RequestState.FAILED
    assert not request._stop_event.is_set()
    with pytest.raises(RuntimeError, match="Cannot fail"):
        request.fail({"error": "second failure"})


def test_fail_on_pending_or_cancelled_is_rejected_without_state_change():
    pending = Request()
    with pytest.raises(RuntimeError, match="Cannot fail"):
        pending.fail({"error": "too early"})
    assert pending.state is RequestState.PENDING
    pending.cancel()
    with pytest.raises(RuntimeError, match="Cannot fail"):
        pending.fail({"error": "cancelled"})
    assert pending.state is RequestState.CANCELLED
    assert pending.is_cancelled() is True
    assert pending._stop_event.is_set()


def test_cancel_and_complete_race_has_one_locked_winner():
    def race_once():
        request = Request()
        request.start()
        gate = threading.Barrier(3)
        outcomes = {}

        def cancel():
            gate.wait()
            outcomes["cancel"] = request.cancel()

        def complete():
            gate.wait()
            try:
                outcomes["complete"] = request.complete()
            except RuntimeError:
                outcomes["complete"] = "rejected"

        cancel_thread = threading.Thread(target=cancel)
        complete_thread = threading.Thread(target=complete)
        cancel_thread.start()
        complete_thread.start()
        gate.wait()
        cancel_thread.join(timeout=2)
        complete_thread.join(timeout=2)
        assert not cancel_thread.is_alive() and not complete_thread.is_alive()

        if request.state is RequestState.CANCELLED:
            assert outcomes == {"cancel": True, "complete": "rejected"}
            assert request.is_cancelled() is True
            assert request._stop_event.is_set()
        else:
            assert request.state is RequestState.COMPLETED
            assert outcomes == {"cancel": False, "complete": True}
            assert request.is_cancelled() is False
            assert not request._stop_event.is_set()

    for _ in range(50):
        race_once()


def test_repr_contains_generated_id_and_state():
    request = Request()
    assert str(request) == f"Request(id={request.id!r}, state=pending)"
    request.start()
    assert str(request) == f"Request(id={request.id!r}, state=running)"
