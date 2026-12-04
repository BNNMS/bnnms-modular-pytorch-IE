"""Internal equal-length batched decode for private InferenceSession caches.

The batch executor never returns or assigns a cache tensor owned by another
session. Each session makes a detached snapshot of its own cache, and receives
independent clones of its own staged result.
"""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter

import torch
from torch import Tensor

from ..core.foundation import TokenValidationError
from .inference import InferenceSession


class BatchCompatibilityError(ValueError):
    """A group is valid individually but not compatible for one model call."""


class BatchSessionBusyError(RuntimeError):
    """A participating session is executing or changing lifecycle state."""


class BatchSessionStateError(RuntimeError):
    """A participating session has no usable ready cache."""


class BatchPreparationError(RuntimeError):
    """Cache copies/concatenation failed before the shared model call began."""


def session_batch_compatibility_key(session: InferenceSession) -> tuple:
    """Return the exact immutable grouping key used by ``decode_sessions``.

    The call is read-only except that a stale session signature is invalidated
    using the existing session rule. It exposes no KV tensor references.
    """
    if not isinstance(session, InferenceSession):
        raise TypeError("Expected an InferenceSession")
    if not session._lock.acquire(blocking=False):
        raise BatchSessionBusyError("A participating inference session is busy")
    try:
        descriptor = _describe_locked(session)
        return _compatibility_key(descriptor)
    finally:
        session._lock.release()


def decode_sessions(
    sessions: Sequence[InferenceSession],
    tokens: Tensor,
    *,
    timings: dict[str, float] | None = None,
) -> tuple[Tensor, ...]:
    """Advance compatible ready sessions through exactly one shared forward.

    ``tokens`` must have shape ``[len(sessions), 1]``. Participants must have
    equal-length batch-one caches and the same model object, model signature,
    execution placement, backend, adapter state, and KV layout. Compatibility
    and token-validation failures leave existing caches alone. A shared model
    execution or staging failure invalidates all participants, as a failed
    single-session cached execution would.
    """
    total_started = perf_counter() if timings is not None else None
    participants = tuple(sessions)
    if not participants:
        raise ValueError("At least one session is required")
    if any(not isinstance(session, InferenceSession) for session in participants):
        raise TypeError("All participants must be InferenceSession instances")
    if len({id(session) for session in participants}) != len(participants):
        raise BatchCompatibilityError(
            "A session cannot appear more than once in a batch"
        )
    if not isinstance(tokens, Tensor):
        raise TokenValidationError("Batched decode tokens must be a tensor")
    if tokens.ndim != 2 or tuple(tokens.shape) != (len(participants), 1):
        raise TokenValidationError(
            "Batched decode tokens must have shape [sessions, 1]"
        )

    acquired: list[InferenceSession] = []
    try:
        stage_started = perf_counter() if timings is not None else None
        for session in sorted(participants, key=id):
            if not session._lock.acquire(blocking=False):
                raise BatchSessionBusyError("A participating inference session is busy")
            acquired.append(session)

        descriptors = [_describe_locked(session) for session in participants]
        _require_compatible(descriptors)
        _record_time(timings, "compatibility_seconds", stage_started)
        first = descriptors[0]
        stage_started = perf_counter() if timings is not None else None
        embedding = first.model.embedding
        if tokens.dtype != torch.long or tokens.device != embedding.weight.device:
            raise TokenValidationError(
                "Batched decode tokens must be int64 on the model device"
            )
        if torch.is_autocast_enabled(tokens.device.type):
            raise TokenValidationError("Autocast is unsupported for session batching")
        if ((tokens < 0) | (tokens >= first.model.config.vocab_size)).any().item():
            raise TokenValidationError("Batched token IDs are outside the vocabulary")
        _record_time(timings, "token_validation_seconds", stage_started)

        # Cache owners return detached copies only after the whole group passes
        # compatibility checks. A preparation failure is safe to retry one
        # session at a time because no shared model call has started.
        with torch.inference_mode():
            stage_started = perf_counter() if timings is not None else None
            try:
                cache_copies = [
                    session._copy_cache_for_batch_locked() for session in participants
                ]
            except Exception as error:
                raise BatchPreparationError(
                    "Could not copy participant caches"
                ) from error
            _record_time(timings, "cache_copy_seconds", stage_started)

            stage_started = perf_counter() if timings is not None else None
            try:
                layer_count = len(cache_copies[0])
                combined_cache = tuple(
                    (
                        torch.cat([cache[layer][0] for cache in cache_copies], dim=0),
                        torch.cat([cache[layer][1] for cache in cache_copies], dim=0),
                    )
                    for layer in range(layer_count)
                )
            except Exception as error:
                raise BatchPreparationError(
                    "Could not stage equal-length session caches"
                ) from error
            _record_time(timings, "cache_concat_seconds", stage_started)

            stage_started = perf_counter() if timings is not None else None
            try:
                logits, result_cache = first.model.forward_with_kv(
                    tokens,
                    combined_cache,
                    adapters=first.adapter_branches,
                )
            except TokenValidationError:
                raise
            except BaseException:
                _invalidate_sessions_locked(participants)
                raise
            _record_time(timings, "model_forward_seconds", stage_started)

            stage_started = perf_counter() if timings is not None else None
            try:
                _validate_model_result(
                    logits,
                    result_cache,
                    descriptors,
                )
                staged_logits = tuple(
                    logits[index : index + 1].clone()
                    for index in range(len(participants))
                )
                staged_caches = tuple(
                    tuple(
                        (
                            key[index : index + 1].clone(),
                            value[index : index + 1].clone(),
                        )
                        for key, value in result_cache
                    )
                    for index in range(len(participants))
                )
            except TokenValidationError:
                raise
            except BaseException:
                _invalidate_sessions_locked(participants)
                raise
            _record_time(timings, "result_separation_seconds", stage_started)

            stage_started = perf_counter() if timings is not None else None
            try:
                for session, descriptor, cache in zip(
                    participants, descriptors, staged_caches, strict=True
                ):
                    session._commit_batched_decode_locked(
                        descriptor.model_signature, cache
                    )
            except BaseException:
                _invalidate_sessions_locked(participants)
                raise
            _record_time(timings, "cache_commit_seconds", stage_started)
            return staged_logits
    finally:
        for session in reversed(acquired):
            session._lock.release()
        _record_time(timings, "total_batch_seconds", total_started)


def _require_compatible(descriptors) -> None:
    expected = descriptors[0]
    expected_key = _compatibility_key(expected)
    for descriptor in descriptors[1:]:
        candidate_key = _compatibility_key(descriptor)
        if candidate_key == expected_key:
            continue
        if candidate_key[0] != expected_key[0]:
            reason = "Batched sessions must use the exact model instance"
        elif candidate_key[4] != expected_key[4]:
            reason = "Batched sessions must have compatible adapter states"
        else:
            reason = "Batched sessions have incompatible execution or cache state"
        raise BatchCompatibilityError(reason)


def _describe_locked(session: InferenceSession):
    try:
        descriptor = session._batch_descriptor_locked()
    except RuntimeError as error:
        raise BatchSessionStateError(str(error)) from error
    if not descriptor.cache_signature_valid:
        session._invalidate_batched_decode_locked()
        raise BatchSessionStateError("Session model signature changed after prefill")
    return descriptor


def _compatibility_key(descriptor) -> tuple:
    return (
        id(descriptor.model),
        descriptor.model_signature,
        descriptor.placement,
        descriptor.backend,
        descriptor.adapter_signature,
        descriptor.cache_layout,
        descriptor.cached_length,
    )


def _validate_model_result(logits, cache, descriptors) -> None:
    batch_size = len(descriptors)
    layer_count = len(descriptors[0].cache_layout)
    if not isinstance(logits, Tensor) or logits.ndim != 3:
        raise RuntimeError("Batched model forward returned invalid logits")
    if logits.shape[0] != batch_size or logits.shape[1] != 1:
        raise RuntimeError("Batched model forward returned an invalid logit batch")
    if not isinstance(cache, tuple) or len(cache) != layer_count:
        raise RuntimeError("Batched model forward returned an invalid KV layer count")
    for layer_index, pair in enumerate(cache):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise RuntimeError("Batched model forward returned invalid KV entries")
        for value_index, tensor in enumerate(pair):
            if not isinstance(tensor, Tensor) or tensor.ndim != 4:
                raise RuntimeError(
                    "Batched model forward returned an invalid KV tensor"
                )
            expected_shape = descriptors[0].cache_layout[layer_index][value_index][0]
            if (
                tensor.shape[0] != batch_size
                or tuple(tensor.shape[1:2]) != expected_shape[0:1]
                or tensor.shape[2] != descriptors[0].cached_length + 1
                or tuple(tensor.shape[3:]) != expected_shape[2:]
            ):
                raise RuntimeError(
                    "Batched model forward returned an incompatible KV shape"
                )
            if tensor.dtype != descriptors[0].cache_layout[layer_index][value_index][2]:
                raise RuntimeError("Batched model forward changed KV dtype")
            if (
                tensor.device
                != descriptors[0].cache_layout[layer_index][value_index][3]
            ):
                raise RuntimeError("Batched model forward changed KV device")
            if (
                tensor.layout
                != descriptors[0].cache_layout[layer_index][value_index][4]
            ):
                raise RuntimeError("Batched model forward changed KV tensor layout")


def _invalidate_sessions_locked(sessions: tuple[InferenceSession, ...]) -> None:
    for session in sessions:
        session._invalidate_batched_decode_locked()


def _record_time(timings, name: str, started: float | None) -> None:
    if timings is not None and started is not None:
        timings[name] = timings.get(name, 0.0) + perf_counter() - started
