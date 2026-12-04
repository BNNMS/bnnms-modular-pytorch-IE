"""Sequential multi-session execution on one shared model residency.

A scheduler owns the sessions it creates, but not the shared resident model.
One call to ``step`` performs at most one prefill or one cached decode forward.
Round-robin selection and per-session caches keep independent requests isolated.
The scheduler state lock and admission-coordinator lock are never held while
creating/closing sessions, running callbacks, or executing model forwards. A
separate turn gate serializes each complete step, including its setup callback.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

import torch
from torch import Tensor

from ..core.foundation import TokenValidationError
from .admission import AdmissionCoordinator
from .batched_execution import (
    BatchCompatibilityError,
    BatchPreparationError,
    BatchSessionBusyError,
    BatchSessionStateError,
    decode_sessions,
    session_batch_compatibility_key,
)
from .inference import InferenceSession
from .requests import RequestState
from .residency import ModelResidencyManager
from .round_robin import RoundRobin


class ExecutionPhase(StrEnum):
    PENDING = "pending"
    PREFILLING = "prefilling"
    READY = "ready"
    DECODING = "decoding"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class ExecutionEvent:
    request_id: str
    operation: str
    phase: ExecutionPhase
    token_id: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class ScheduledRequestSnapshot:
    request_id: str
    lifecycle_state: RequestState
    phase: ExecutionPhase
    max_new_tokens: int
    generated_tokens: tuple[int, ...]
    session_id: str | None
    error: str | None
    cleanup_error: str | None


@dataclass(frozen=True)
class ExecutionSchedulerSnapshot:
    pending_ids: tuple[str, ...]
    active_ids: frozenset[str]
    ready_ids: tuple[str, ...]
    requests: Mapping[str, ScheduledRequestSnapshot]
    closed: bool


@dataclass(eq=False)
class _ScheduledRequest:
    request_id: str
    prompt: Tensor
    max_new_tokens: int
    configure_session: Callable[[InferenceSession], None] | None
    on_token: Callable[[str, int], None] | None
    phase: ExecutionPhase = ExecutionPhase.PENDING
    session_id: str | None = None
    session: InferenceSession | None = None
    logits: Tensor | None = None
    generated_tokens: list[int] = field(default_factory=list)
    in_flight: bool = False
    finalizing: bool = False
    cleanup_started: bool = False
    finalization_done: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    cleanup_error: str | None = None


class SequentialExecutionScheduler:
    """Advance independent sessions sequentially over one ModelResidencyManager.

    The caller registers the model once, then passes its residency ID here. Each
    admitted request gets its own manager-created InferenceSession. The scheduler
    never reads or mutates a session's KV cache. It uses only the public
    ``prefill_for_generation``, ``decode``, ``metadata``, and ``close`` APIs.

    ``configure_session`` is an optional per-request adapter/setup callback. It
    runs without scheduler, coordinator, or residency-manager locks held.
    """

    def __init__(
        self,
        residency_manager: ModelResidencyManager,
        residency_id: str,
        *,
        capacity: int,
        max_batch_size: int = 1,
    ):
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        residencies = {
            item.residency_id for item in residency_manager.list_residencies()
        }
        if residency_id not in residencies:
            raise KeyError(f"Unknown model residency {residency_id}")
        self._residency_manager = residency_manager
        self._residency_id = residency_id
        self._admission = AdmissionCoordinator(capacity)
        self._round_robin = RoundRobin()
        self._records: dict[str, _ScheduledRequest] = {}
        self._lock = threading.Lock()
        self._turn_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._closed = False
        self._capacity = capacity
        self._max_batch_size = max_batch_size

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    def submit(
        self,
        prompt: Tensor,
        max_new_tokens: int,
        *,
        submission_key: str | None = None,
        configure_session: Callable[[InferenceSession], None] | None = None,
        on_token: Callable[[str, int], None] | None = None,
    ) -> str:
        """Queue a one-row prompt and independent generation budget."""
        if not isinstance(prompt, Tensor):
            raise TypeError("prompt must be a torch.Tensor")
        if prompt.ndim != 2 or prompt.size(0) != 1 or prompt.size(1) < 1:
            raise ValueError("prompt must have shape [1, nonzero sequence]")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if configure_session is not None and not callable(configure_session):
            raise TypeError("configure_session must be callable")
        if on_token is not None and not callable(on_token):
            raise TypeError("on_token must be callable")
        prompt_copy = prompt.detach().clone()

        with self._lock:
            if self._closed:
                raise RuntimeError("Execution scheduler is closed")
            request_id = self._admission.submit(submission_key=submission_key)
            record = _ScheduledRequest(
                request_id=request_id,
                prompt=prompt_copy,
                max_new_tokens=max_new_tokens,
                configure_session=configure_session,
                on_token=on_token,
            )
            record.finalization_done.set()
            self._records[request_id] = record
            return request_id

    def cancel(self, request_id: str) -> bool:
        """Cancel pending work or signal active work without freeing a live slot."""
        self._validate_request_id(request_id)
        finish_now = False
        with self._lock:
            if self._closed:
                return False
            record = self._records.get(request_id)
            if record is None or not self._admission.cancel(request_id):
                return False
            self._round_robin.remove(request_id)
            if request_id in self._admission.snapshot().active_ids:
                record.phase = ExecutionPhase.CANCELLING
                finish_now = not record.in_flight
            else:
                record.phase = ExecutionPhase.CANCELLED
        if finish_now:
            self._finish_cancelled(record)
        return True

    def step(self) -> ExecutionEvent | None:
        """Preserve the sequential one-request work-turn contract."""
        events = self._step_turn(batch_limit=1, batch_decode=False)
        return events[0] if events else None

    def set_max_batch_size(self, max_batch_size: int) -> None:
        """Configure the maximum group size used by explicit batch advances."""
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        with self._lock:
            if self._closed:
                raise RuntimeError("Execution scheduler is closed")
            self._max_batch_size = max_batch_size

    def step_batch(self) -> tuple[ExecutionEvent, ...]:
        """Run one prefill or one compatible group up to ``max_batch_size``."""
        return self._step_turn(batch_limit=self._max_batch_size, batch_decode=True)

    def _step_turn(
        self, *, batch_limit: int, batch_decode: bool
    ) -> tuple[ExecutionEvent, ...]:
        with self._turn_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Execution scheduler is closed")
                admission = self._admission.snapshot()
                if admission.pending_ids and len(admission.active_ids) < self._capacity:
                    request_id = self._admission.admit_next()
                    if request_id is None:
                        return ()
                    record = self._records[request_id]
                    record.phase = ExecutionPhase.PREFILLING
                    record.in_flight = True
                    prefill_record = record
                    decode_leader = None
                    compatibility_candidates = ()
                else:
                    selected = self._round_robin.select(1)
                    if not selected:
                        return ()
                    decode_leader = self._records[selected[0]]
                    compatibility_candidates = tuple(
                        request_id
                        for request_id in self._round_robin.snapshot()
                        if request_id != decode_leader.request_id
                    )
                    prefill_record = None
                    decode_leader.phase = ExecutionPhase.DECODING
                    decode_leader.in_flight = True

            if prefill_record is not None:
                return (self._execute_prefill(prefill_record),)
            if not batch_decode:
                return (self._execute_decode(decode_leader),)
            return self._execute_decode_batch(
                decode_leader, compatibility_candidates, batch_limit
            )

    def advance(self, max_steps: int = 1) -> tuple[ExecutionEvent, ...]:
        """Run at most ``max_steps`` sequential work units and return their events."""
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")
        events = []
        for _ in range(max_steps):
            event = self.step()
            if event is None:
                break
            events.append(event)
        return tuple(events)

    def advance_batch(self, max_steps: int = 1) -> tuple[ExecutionEvent, ...]:
        """Run a bounded number of turns, flattening per-request batch events.

        ``step`` and ``advance`` remain the sequential reference path. Batching
        is explicitly selected through this method and limited by the
        constructor's ``max_batch_size``.
        """
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")
        events = []
        for _ in range(max_steps):
            group_events = self.step_batch()
            if not group_events:
                break
            events.extend(group_events)
        return tuple(events)

    def _execute_decode_batch(
        self,
        leader: _ScheduledRequest,
        candidate_ids: tuple[str, ...],
        batch_limit: int,
    ) -> tuple[ExecutionEvent, ...]:
        """Group the RR leader with compatible peers and issue one shared call.

        The leader is selected and rotated before compatibility scanning.
        Compatible peers are removed and appended to the RR tail when selected.
        Incompatible/busy peers remain in rotation, preventing the same
        compatible subgroup from repeatedly jumping ahead of unrelated work.
        """
        try:
            if leader.session is None:
                raise BatchSessionStateError("Ready request has no session")
            leader_key = session_batch_compatibility_key(leader.session)
            leader_error = None
        except (BatchSessionBusyError, BatchSessionStateError) as error:
            leader_key = None
            leader_error = error

        group = [leader]
        if leader_error is None and batch_limit > 1:
            for request_id in candidate_ids:
                if len(group) >= batch_limit:
                    break
                with self._lock:
                    candidate = self._records.get(request_id)
                    if (
                        candidate is None
                        or candidate.phase is not ExecutionPhase.READY
                        or self._admission.state_of(request_id)
                        is not RequestState.RUNNING
                    ):
                        continue
                    candidate_session = candidate.session
                if candidate_session is None:
                    continue
                try:
                    candidate_key = session_batch_compatibility_key(candidate_session)
                except (BatchSessionBusyError, BatchSessionStateError):
                    continue
                if candidate_key == leader_key:
                    group.append(candidate)

        # Recheck cancellation and reserve only selected compatible peers. The
        # RR leader was already rotated by select(1). Move each additional batch
        # member to the tail too, while incompatible requests keep their place.
        cancelled = []
        selected = []
        with self._lock:
            for record in group:
                if self._admission.cancellation_requested(record.request_id):
                    record.in_flight = False
                    record.phase = ExecutionPhase.CANCELLING
                    self._round_robin.remove(record.request_id)
                    cancelled.append(record)
                elif record is leader:
                    selected.append(record)
                elif record.phase is ExecutionPhase.READY and not record.in_flight:
                    self._round_robin.remove(record.request_id)
                    self._round_robin.add(record.request_id)
                    record.in_flight = True
                    record.phase = ExecutionPhase.DECODING
                    selected.append(record)

        events_by_id = {
            record.request_id: self._finish_cancelled(record) for record in cancelled
        }
        if not selected:
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )

        if isinstance(leader_error, BatchSessionBusyError):
            cancelled = self._restore_ready_candidates((leader,))
            for record in cancelled:
                events_by_id[record.request_id] = self._finish_cancelled(record)
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )

        if leader_error is not None:
            events_by_id[leader.request_id] = self._execute_decode(leader)
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )

        tokens_by_id = {}
        token_ids_by_id = {}
        token_failures = {}
        for record in selected:
            try:
                if record.logits is None:
                    raise RuntimeError("Ready request is missing prefill logits")
                token = record.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tokens_by_id[record.request_id] = token
                token_ids_by_id[record.request_id] = int(token[0, 0].item())
            except Exception as error:  # noqa: BLE001 - isolate tensor row failures
                token_failures[record.request_id] = error
        for record in selected:
            if record.request_id in token_failures:
                events_by_id[record.request_id] = self._finish_failure_or_cancellation(
                    record, token_failures[record.request_id]
                )
        selected = [record for record in selected if record.request_id in tokens_by_id]
        if not selected:
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )

        # A cancellation can win after compatibility selection but before the
        # shared model call. Remove those rows before building the batch input.
        cancelled_before_execution = []
        with self._lock:
            for record in selected:
                if self._admission.cancellation_requested(record.request_id):
                    record.in_flight = False
                    record.phase = ExecutionPhase.CANCELLING
                    self._round_robin.remove(record.request_id)
                    cancelled_before_execution.append(record)
        for record in cancelled_before_execution:
            events_by_id[record.request_id] = self._finish_cancelled(record)
        selected = [
            record for record in selected if record not in cancelled_before_execution
        ]
        if not selected:
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )

        tokens = torch.cat(
            [tokens_by_id[record.request_id] for record in selected], dim=0
        )
        token_ids = tuple(token_ids_by_id[record.request_id] for record in selected)
        try:
            logits = decode_sessions(
                tuple(record.session for record in selected), tokens
            )
        except BatchSessionBusyError:
            # No model call occurred. Restore eligibility and defer to a later
            # turn instead of blocking or failing unrelated requests.
            cancelled_after_busy = self._restore_ready_candidates(selected)
            for record in cancelled_after_busy:
                events_by_id[record.request_id] = self._finish_cancelled(record)
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )
        except (
            BatchCompatibilityError,
            BatchPreparationError,
            BatchSessionStateError,
            TokenValidationError,
        ):
            # Typed preflight failures guarantee no shared forward occurred.
            # Fall back to independent session calls for the selected rows.
            for record in selected:
                events_by_id[record.request_id] = self._execute_decode(record)
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )
        except Exception as error:  # noqa: BLE001 - shared execution failure invalidates the group
            # Shared forward failures invalidate the group in decode_sessions.
            for record in selected:
                events_by_id[record.request_id] = self._finish_failure_or_cancellation(
                    record, error
                )
            return tuple(
                events_by_id[request_id]
                for request_id in (leader.request_id, *candidate_ids)
                if request_id in events_by_id
            )

        for record, token_id, next_logits in zip(
            selected, token_ids, logits, strict=True
        ):
            events_by_id[record.request_id] = self._deliver_batched_member_output(
                record, token_id, next_logits
            )
        return tuple(
            events_by_id[request_id]
            for request_id in (leader.request_id, *candidate_ids)
            if request_id in events_by_id
        )

    def _deliver_batched_member_output(
        self, record: _ScheduledRequest, token_id: int, next_logits: Tensor
    ) -> ExecutionEvent:
        """Deliver one row after the shared call, without harming group peers."""
        with self._lock:
            cancelled_before_delivery = self._admission.cancellation_requested(
                record.request_id
            )
            if cancelled_before_delivery:
                record.in_flight = False
                record.phase = ExecutionPhase.CANCELLING
        if cancelled_before_delivery:
            return self._finish_cancelled(record)

        delivered = False
        if record.on_token is not None:
            try:
                record.on_token(record.request_id, token_id)
                delivered = True
            except Exception as error:  # noqa: BLE001 - isolate output callback failure to this request
                return self._finish_failure_or_cancellation(record, error)

        with self._lock:
            record.in_flight = False
            if self._admission.cancellation_requested(record.request_id):
                if delivered:
                    record.generated_tokens.append(token_id)
                record.phase = ExecutionPhase.CANCELLING
                cancelled = True
                completed = False
            else:
                record.generated_tokens.append(token_id)
                record.logits = next_logits
                completed = len(record.generated_tokens) >= record.max_new_tokens
                if completed:
                    if not self._admission.complete(record.request_id):
                        raise RuntimeError("Batched completed request was not active")
                    self._round_robin.remove(record.request_id)
                    record.phase = ExecutionPhase.COMPLETED
                    record.finalizing = True
                    record.cleanup_started = True
                    record.finalization_done.clear()
                else:
                    record.phase = ExecutionPhase.READY
                cancelled = False

        if cancelled:
            event = self._finish_cancelled(record)
            if delivered:
                return ExecutionEvent(
                    record.request_id,
                    "cancel",
                    record.phase,
                    token_id=token_id,
                    error=event.error,
                )
            return event
        if completed:
            self._close_terminal_session(record)
        return ExecutionEvent(
            record.request_id,
            "decode",
            record.phase,
            token_id=token_id,
            error=record.cleanup_error if completed else None,
        )

    def _restore_ready_candidates(self, candidates):
        cancelled = []
        with self._lock:
            for record in candidates:
                if self._admission.cancellation_requested(record.request_id):
                    record.in_flight = False
                    record.phase = ExecutionPhase.CANCELLING
                    self._round_robin.remove(record.request_id)
                    cancelled.append(record)
                else:
                    record.in_flight = False
                    record.phase = ExecutionPhase.READY
        return tuple(cancelled)

    def request_snapshot(self, request_id: str) -> ScheduledRequestSnapshot | None:
        self._validate_request_id(request_id)
        with self._lock:
            record = self._records.get(request_id)
            if record is None:
                return None
            return self._snapshot_record_locked(record)

    def _execute_prefill(self, record: _ScheduledRequest) -> ExecutionEvent:
        try:
            if self._admission.cancellation_requested(record.request_id):
                return self._finish_cancelled(record)
            session_id = self._residency_manager.create_session(self._residency_id)
            with self._lock:
                record.session_id = session_id
            session = self._residency_manager.get_session(session_id)
            with self._lock:
                record.session = session
            if self._admission.cancellation_requested(record.request_id):
                return self._finish_cancelled(record)

            if record.configure_session is not None:
                record.configure_session(session)
            if self._admission.cancellation_requested(record.request_id):
                return self._finish_cancelled(record)

            metadata = session.metadata
            if (
                record.prompt.size(1) + record.max_new_tokens
                > metadata.config.max_seq_len
            ):
                raise ValueError("Prompt and generation must fit within max_seq_len")
            logits = session.prefill_for_generation(record.prompt)
        except Exception as error:  # noqa: BLE001 - isolate model/runtime execution failure to this request
            return self._finish_failure_or_cancellation(record, error)

        with self._lock:
            record.in_flight = False
            if self._admission.cancellation_requested(record.request_id):
                record.phase = ExecutionPhase.CANCELLING
                cancelled = True
                completed = False
            elif record.max_new_tokens == 0:
                completed = self._admission.complete(record.request_id)
                if not completed:
                    raise RuntimeError("Prefilled request could not complete")
                record.phase = ExecutionPhase.COMPLETED
                record.finalizing = True
                record.cleanup_started = True
                record.finalization_done.clear()
                cancelled = False
            else:
                record.logits = logits
                record.phase = ExecutionPhase.READY
                self._round_robin.add(record.request_id)
                return ExecutionEvent(record.request_id, "prefill", record.phase)

        if cancelled:
            return self._finish_cancelled(record)
        self._close_terminal_session(record)
        return ExecutionEvent(record.request_id, "complete", record.phase)

    def _execute_decode(self, record: _ScheduledRequest) -> ExecutionEvent:
        try:
            if self._admission.cancellation_requested(record.request_id):
                return self._finish_cancelled(record)
            if record.session is None or record.logits is None:
                raise RuntimeError("Ready request is missing session or logits")
            token = record.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = int(token[0, 0].item())
            next_logits = record.session.decode(token)
        except Exception as error:  # noqa: BLE001 - isolate model/runtime execution failure to this request
            return self._finish_failure_or_cancellation(record, error)

        with self._lock:
            cancelled_before_delivery = self._admission.cancellation_requested(
                record.request_id
            )
            if cancelled_before_delivery:
                record.in_flight = False
                record.phase = ExecutionPhase.CANCELLING
        if cancelled_before_delivery:
            return self._finish_cancelled(record)

        delivered = False
        if record.on_token is not None:
            try:
                record.on_token(record.request_id, token_id)
                delivered = True
            except Exception as error:  # noqa: BLE001 - isolate output callback failure to this request
                return self._finish_failure_or_cancellation(record, error)

        with self._lock:
            record.in_flight = False
            if self._admission.cancellation_requested(record.request_id):
                if delivered:
                    record.generated_tokens.append(token_id)
                record.phase = ExecutionPhase.CANCELLING
                cancelled = True
                completed = False
            else:
                record.generated_tokens.append(token_id)
                record.logits = next_logits
                completed = len(record.generated_tokens) >= record.max_new_tokens
                if completed:
                    if not self._admission.complete(record.request_id):
                        raise RuntimeError("Completed request was not active")
                    self._round_robin.remove(record.request_id)
                    record.phase = ExecutionPhase.COMPLETED
                    record.finalizing = True
                    record.cleanup_started = True
                    record.finalization_done.clear()
                else:
                    record.phase = ExecutionPhase.READY
                cancelled = False

        if cancelled:
            event = self._finish_cancelled(record)
            if delivered:
                return ExecutionEvent(
                    record.request_id,
                    "cancel",
                    record.phase,
                    token_id=token_id,
                    error=event.error,
                )
            return event
        if completed:
            self._close_terminal_session(record)
        return ExecutionEvent(
            request_id=record.request_id,
            operation="decode",
            phase=record.phase,
            token_id=token_id,
        )

    def _finish_failure_or_cancellation(
        self, record: _ScheduledRequest, error: Exception
    ) -> ExecutionEvent:
        with self._lock:
            record.in_flight = False
            self._round_robin.remove(record.request_id)
            if self._admission.cancellation_requested(record.request_id):
                record.phase = ExecutionPhase.CANCELLING
                cancelled = True
            else:
                if not self._admission.fail(
                    record.request_id,
                    {"error": f"{type(error).__name__}: {error}"},
                ):
                    raise RuntimeError("Failed request was not active") from error
                record.phase = ExecutionPhase.FAILED
                record.error = f"{type(error).__name__}: {error}"
                record.finalizing = True
                record.cleanup_started = True
                record.finalization_done.clear()
                cancelled = False
        if cancelled:
            return self._finish_cancelled(record)
        self._close_terminal_session(record)
        return ExecutionEvent(
            record.request_id, "failed", record.phase, error=record.error
        )

    def _finish_cancelled(self, record: _ScheduledRequest) -> ExecutionEvent:
        with self._lock:
            if record.finalizing:
                wait_for = record.finalization_done
                owns_finalization = False
            else:
                wait_for = None
                request_state = self._admission.state_of(record.request_id)
                active = record.request_id in self._admission.snapshot().active_ids
                if request_state is not RequestState.CANCELLED:
                    record.in_flight = False
                    return ExecutionEvent(record.request_id, "cancel", record.phase)
                if active:
                    record.finalizing = True
                    record.cleanup_started = True
                    record.finalization_done.clear()
                    record.in_flight = False
                    owns_finalization = True
                else:
                    record.phase = ExecutionPhase.CANCELLED
                    record.in_flight = False
                    return ExecutionEvent(record.request_id, "cancel", record.phase)

        if not owns_finalization:
            wait_for.wait()
            return ExecutionEvent(record.request_id, "cancel", record.phase)

        cleanup_error = self._close_session_external(record)
        with self._lock:
            if not self._admission.acknowledge_stopped(record.request_id):
                raise RuntimeError(
                    "Cancelled active request was not awaiting stop acknowledgement"
                )
            record.phase = ExecutionPhase.CANCELLED
            self._record_cleanup_result_locked(record, cleanup_error)
            record.finalizing = False
            record.finalization_done.set()
        return ExecutionEvent(
            record.request_id,
            "cancel",
            record.phase,
            error=record.cleanup_error,
        )

    def _close_terminal_session(self, record: _ScheduledRequest) -> None:
        cleanup_error = self._close_session_external(record)
        with self._lock:
            self._record_cleanup_result_locked(record, cleanup_error)
            record.finalizing = False
            record.finalization_done.set()

    def _close_session_external(self, record: _ScheduledRequest) -> str | None:
        """Close one manager-owned session without scheduler/coordinator locks."""
        session_id = record.session_id
        if session_id is None:
            return None
        try:
            self._residency_manager.close_session(session_id)
        except Exception as error:  # noqa: BLE001 - isolate session cleanup failure to this request
            return f"{type(error).__name__}: {error}"
        return None

    @staticmethod
    def _record_cleanup_result_locked(
        record: _ScheduledRequest, cleanup_error: str | None
    ) -> None:
        record.cleanup_error = cleanup_error
        if cleanup_error is None:
            record.session = None
            record.session_id = None

    def _validate_request_id(self, request_id: str) -> None:
        if not isinstance(request_id, str):
            raise TypeError("request_id must be a string")
        if request_id == "":
            raise ValueError("request_id must not be empty")

    def close(self) -> None:
        """Cancel all outstanding work and close sessions owned by this scheduler.

        The shared model residency remains registered and is never unloaded.
        Closing waits for a current sequential turn to leave model execution,
        then acknowledges active cancellation and closes each session once.
        """
        with self._shutdown_lock:
            with self._lock:
                if self._closed:
                    return
                self._closed = True

            # Wait for the one current prefill/decode call, without holding state
            # or coordinator locks. New turns observe _closed and cannot start.
            with self._turn_lock:
                pass

            to_finalize = []
            with self._lock:
                for request_id, record in self._records.items():
                    state = self._admission.state_of(request_id)
                    if state is RequestState.PENDING:
                        self._admission.cancel(request_id)
                        record.phase = ExecutionPhase.CANCELLED
                    elif state is RequestState.RUNNING:
                        self._admission.cancel(request_id)
                        record.phase = ExecutionPhase.CANCELLING
                    self._round_robin.remove(request_id)
                    state = self._admission.state_of(request_id)
                    active = request_id in self._admission.snapshot().active_ids
                    if state is RequestState.CANCELLED and active:
                        record.phase = ExecutionPhase.CANCELLING
                        if not record.finalizing:
                            to_finalize.append(record)
                    elif state is RequestState.CANCELLED:
                        record.phase = ExecutionPhase.CANCELLED

            for record in to_finalize:
                self._finish_cancelled(record)
            with self._lock:
                finalizations = tuple(
                    record.finalization_done
                    for record in self._records.values()
                    if record.finalizing
                )
            for finalization_done in finalizations:
                finalization_done.wait()

    def _snapshot_record_locked(self, record: _ScheduledRequest):
        lifecycle = self._admission.state_of(record.request_id)
        if lifecycle is None:
            raise RuntimeError("Scheduled request has no admission record")
        return ScheduledRequestSnapshot(
            request_id=record.request_id,
            lifecycle_state=lifecycle,
            phase=record.phase,
            max_new_tokens=record.max_new_tokens,
            generated_tokens=tuple(record.generated_tokens),
            session_id=record.session_id,
            error=record.error,
            cleanup_error=record.cleanup_error,
        )

    def snapshot(self) -> ExecutionSchedulerSnapshot:
        with self._lock:
            admission = self._admission.snapshot()
            requests = {
                request_id: self._snapshot_record_locked(record)
                for request_id, record in self._records.items()
            }
            return ExecutionSchedulerSnapshot(
                pending_ids=admission.pending_ids,
                active_ids=admission.active_ids,
                ready_ids=self._round_robin.snapshot(),
                requests=MappingProxyType(requests),
                closed=self._closed,
            )

    def __len__(self) -> int:
        """Return admitted execution count, not pending request count."""
        with self._lock:
            return len(self._admission)
