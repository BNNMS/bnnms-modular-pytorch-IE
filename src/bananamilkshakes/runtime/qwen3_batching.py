"""Qwen3 session batches with transactional row-owned state."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter

import torch
from torch import Tensor

from .qwen3_inference import GenerationStep, Qwen3InferenceSession


class Qwen3BatchCompatibilityError(ValueError):
    """Sessions cannot share one Qwen3 forward."""


class Qwen3BatchStateError(RuntimeError):
    """A session is not ready for the requested batch phase."""


def batch_compatibility_key(session: Qwen3InferenceSession) -> tuple:
    """Return a read-only key for selecting equal-arithmetic session peers."""
    if not isinstance(session, Qwen3InferenceSession):
        raise TypeError("Expected a Qwen3InferenceSession")
    if not session._lock.acquire(blocking=False):
        raise Qwen3BatchStateError("Qwen3 session is busy")
    try:
        session._require_open()
        return _compatibility_key_locked(session)
    finally:
        session._lock.release()


def prefill_sessions(
    sessions: Sequence[Qwen3InferenceSession],
    cancel_events: Sequence[object | None] | None = None,
    *,
    timings: dict[str, float] | None = None,
) -> tuple[bool, ...]:
    """Run compatible staged prompts once and commit independent row state."""
    participants = _acquire_sessions(sessions)
    started = perf_counter() if timings is not None else None
    try:
        _require_same_key(participants)
        states = [session._generation for session in participants]
        if any(state is None or "pending_prompt" not in state for state in states):
            raise Qwen3BatchStateError("Every session must have a staged prompt")
        prompts = [state["pending_prompt"] for state in states]
        _require_cancel_events(participants, cancel_events)
        use_cache = states[0]["use_cache"]
        if any(state["use_cache"] != use_cache for state in states):
            raise Qwen3BatchCompatibilityError("Cache modes must match")
        lengths = [prompt.shape[1] for prompt in prompts]
        input_ids = torch.cat(prompts, dim=0) if len(set(lengths)) == 1 else None
        if input_ids is not None:
            _validate_input_ids(participants[0], input_ids)
        _require_cancel_events(participants, cancel_events)
        if input_ids is None and use_cache:
            logits, batched_cache = _cached_padded_prefill(
                participants[0], [prompt[0] for prompt in prompts]
            )
        elif input_ids is None:
            logits, batched_cache = _uncached_rows_forward(
                participants[0], [prompt[0] for prompt in prompts]
            )
        else:
            logits, batched_cache = participants[0]._residency.forward(
                participants[0],
                input_ids,
                use_cache=use_cache,
                logits_to_keep=1,
            )
        _validate_logits(logits, len(participants), 1, participants[0])
        rows = tuple(logits[i : i + 1].clone() for i in range(len(participants)))
        caches = None
        if use_cache:
            _cache_rows(batched_cache, len(participants), max(lengths))
            split_started = perf_counter() if timings is not None else None
            caches = _split_variable_cache(batched_cache, lengths, participants[0])
            _record(timings, "cache_split_seconds", split_started)

        commit = []
        events = _events_for(participants, cancel_events)
        backups = [
            (
                session._history,
                session._cache,
                session._cache_tokens,
                session._cache_revision,
                session._next_logits,
                state["logits"],
                state["done_reason"],
                state.get("pending_prompt"),
            )
            for session, state in zip(participants, states, strict=True)
        ]
        try:
            for index, (session, state, prompt, row) in enumerate(
                zip(participants, states, prompts, rows, strict=True)
            ):
                event = events[index]
                if event is not None and event.is_set():
                    state["done_reason"] = "cancelled"
                    state.pop("pending_prompt", None)
                    commit.append(False)
                    continue
                session._history = [int(token) for token in prompt[0].tolist()]
                state["logits"] = row
                state.pop("pending_prompt", None)
                if use_cache:
                    session._record_cache(caches[index], tuple(session._history), row)
                else:
                    session._invalidate_cache()
                commit.append(True)
        except BaseException:
            for session, state, backup in zip(
                participants, states, backups, strict=True
            ):
                (
                    session._history,
                    session._cache,
                    session._cache_tokens,
                    session._cache_revision,
                    session._next_logits,
                    state["logits"],
                    state["done_reason"],
                    pending_prompt,
                ) = backup
                if pending_prompt is not None:
                    state["pending_prompt"] = pending_prompt
                else:
                    state.pop("pending_prompt", None)
            raise
        return tuple(commit)
    finally:
        _release_sessions(participants)
        _record(timings, "prefill_batch_seconds", started)


def advance_generation_batch(
    sessions: Sequence[Qwen3InferenceSession],
    cancel_events: Sequence[object | None] | None = None,
    *,
    timings: dict[str, float] | None = None,
) -> tuple[GenerationStep | BaseException, ...]:
    """Sample rows independently, then transactionally advance one shared step."""
    participants = _acquire_sessions(sessions)
    started = perf_counter() if timings is not None else None
    generator_states = {}
    try:
        _require_same_key(participants)
        states = [session._generation for session in participants]
        if any(
            state is None or "pending_prompt" in state or state["logits"] is None
            for state in states
        ):
            raise Qwen3BatchStateError("Every session must be ready to generate")
        cache_mode = states[0]["use_cache"]
        if any(state["use_cache"] != cache_mode for state in states):
            raise Qwen3BatchCompatibilityError("Cache modes must match")
        events = _events_for(participants, cancel_events)
        outcomes: list[GenerationStep | BaseException | None] = [None] * len(
            participants
        )
        candidates: dict[int, tuple[int, str | None]] = {}

        for index, (session, state, event) in enumerate(
            zip(participants, states, events, strict=True)
        ):
            if event is not None and event.is_set():
                state["done_reason"] = "cancelled"
                outcomes[index] = GenerationStep(None, True, "cancelled")
                continue
            if state["done_reason"] is not None:
                outcomes[index] = GenerationStep(None, True, state["done_reason"])
                continue
            generator = state["generator"]
            generator_states[index] = generator.get_state().clone()
            try:
                session._check_context_length(len(session._history) + 1)
                token_id = session._sample_next_token(state)
            except Exception as error:  # noqa: BLE001 - isolate row sampling failures
                generator.set_state(generator_states[index])
                outcomes[index] = error
                continue
            if token_id in state["stop_ids"]:
                finish_reason = "stop"
            elif (
                len(state["generated"]) + 1 >= state["max_new_tokens"]
                or len(session._history) + 1 == session._context_limit()
            ):
                finish_reason = "length"
            else:
                finish_reason = None
            candidates[index] = (token_id, finish_reason)

        continuing = [
            index
            for index, (_token, finish_reason) in candidates.items()
            if finish_reason is None
        ]
        next_logits: dict[int, Tensor] = {}
        next_caches = None
        if continuing:
            stage_started = perf_counter() if timings is not None else None
            if cache_mode:
                cache_sessions = [participants[index] for index in continuing]
                _validate_session_caches(cache_sessions)
                cache_lengths = _validate_session_caches(cache_sessions)
                combined_cache = _combine_caches(cache_sessions, cache_lengths)
                _record(timings, "cache_staging_seconds", stage_started)
                input_ids = torch.tensor(
                    [[candidates[index][0]] for index in continuing],
                    dtype=torch.long,
                    device=participants[0].device,
                )
                cache_positions = max(cache_lengths)
                attention_mask = _cached_decode_mask(
                    cache_lengths, cache_positions, participants[0]
                )
                position_ids = torch.tensor(
                    cache_lengths, dtype=torch.long, device=participants[0].device
                ).unsqueeze(1)
                logits, batched_cache = participants[0]._residency.forward(
                    participants[0],
                    input_ids,
                    cache=combined_cache,
                    use_cache=True,
                    logits_to_keep=1,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                _validate_logits(logits, len(continuing), 1, participants[0])
                _cache_rows(
                    batched_cache,
                    len(continuing),
                    cache_positions + 1,
                )
                split_started = perf_counter() if timings is not None else None
                next_caches = _split_variable_cache(
                    batched_cache,
                    [length + 1 for length in cache_lengths],
                    participants[0],
                    appended_position=cache_positions,
                )
                _record(timings, "cache_split_seconds", split_started)
            else:
                rows = [
                    participants[index]._history + [candidates[index][0]]
                    for index in continuing
                ]
                logits, _ = _uncached_rows_forward(
                    participants[0],
                    [
                        torch.tensor(
                            row, dtype=torch.long, device=participants[0].device
                        )
                        for row in rows
                    ],
                )
                _validate_logits(logits, len(continuing), 1, participants[0])
            for row, index in enumerate(continuing):
                next_logits[index] = logits[row : row + 1].clone()
            _record(timings, "batch_forward_seconds", stage_started)

        backups = [
            _session_snapshot(session, state)
            for session, state in zip(participants, states, strict=True)
        ]
        try:
            for index, (session, state, event) in enumerate(
                zip(participants, states, events, strict=True)
            ):
                candidate = candidates.get(index)
                if candidate is None:
                    continue
                token_id, finish_reason = candidate
                if event is not None and event.is_set():
                    generator = state["generator"]
                    generator.set_state(generator_states[index])
                    state["done_reason"] = "cancelled"
                    outcomes[index] = GenerationStep(None, True, "cancelled")
                    continue
                session._history = [*session._history, token_id]
                state["generated"] = [*state["generated"], token_id]
                if finish_reason is None:
                    state["logits"] = next_logits[index]
                    if cache_mode:
                        local_index = continuing.index(index)
                        session._record_cache(
                            next_caches[local_index],
                            tuple(session._history),
                            next_logits[index],
                        )
                    else:
                        session._invalidate_cache()
                else:
                    state["done_reason"] = finish_reason
                outcomes[index] = GenerationStep(
                    token_id, finish_reason is not None, finish_reason
                )
        except BaseException:
            for session, state, snapshot in zip(
                participants, states, backups, strict=True
            ):
                _restore_session(session, state, snapshot)
            for index, generator_state in generator_states.items():
                states[index]["generator"].set_state(generator_state)
            raise

        results = tuple(
            outcome if outcome is not None else GenerationStep(None, True, "cancelled")
            for outcome in outcomes
        )
        for index, (session, state, result) in enumerate(
            zip(participants, states, results, strict=True)
        ):
            callback = state["on_token"]
            if result.token_id is not None and callback is not None:
                try:
                    callback(result.token_id)
                except Exception as error:  # noqa: BLE001 - isolate row output failure
                    session._invalidate_cache()
                    session._generation = None
                    results = (*results[:index], error, *results[index + 1 :])
        return results
    except BaseException:
        for index, generator_state in generator_states.items():
            state = participants[index]._generation
            if state is not None:
                state["generator"].set_state(generator_state)
        raise
    finally:
        _release_sessions(participants)
        _record(timings, "generation_batch_seconds", started)


def _compatibility_key_locked(session):
    residency = session._residency
    residency.verify_foundation()
    state = session._generation
    if state is None:
        raise Qwen3BatchStateError("Session has no generation in progress")
    if (
        state["composition_revision"] != session._revision
        or state["composition_ids"] != tuple(sorted(session._active))
        or state.get("composition_components", ())
        != tuple(
            sorted(
                (a, b, identity)
                for (a, b), identity in session._active_components.items()
            )
        )
    ):
        raise Qwen3BatchStateError("Composition changed during generation")
    modules = tuple(
        (
            module_id,
            residency.loaded[module_id].fingerprint,
            residency.loaded[module_id].parents,
        )
        for module_id in sorted(session._active)
    )
    components = tuple(
        (
            pair,
            identity,
            residency.loaded_format4[(*pair, identity)].component["component_type"],
            tuple(
                (
                    dep["logical_module_id"],
                    dep["component_id"],
                    dep["component_identity_sha256"],
                    dep["tensor_fingerprint"],
                )
                for dep in residency.loaded_format4[(*pair, identity)].component[
                    "dependencies"
                ]
            ),
        )
        for pair, identity in sorted(session._active_components.items())
    )
    prompt = state.get("pending_prompt")
    if prompt is not None:
        phase = "prefill"
        cache_length = 0
        cache_kind = None
    else:
        phase = "decode"
        if state["use_cache"]:
            _validate_session_caches((session,))
            cache_length = len(session._cache_tokens)
            cache_kind = type(session._cache)
        else:
            cache_length = 0
            cache_kind = None
    model = residency.model
    return (
        id(residency),
        residency.foundation_identity.get("path"),
        residency.foundation_fingerprint,
        str(residency.device),
        str(next(model.parameters()).dtype),
        getattr(model.config, "_attn_implementation", None),
        getattr(model.config, "rope_scaling", None).__repr__(),
        modules,
        components,
        state["use_cache"],
        phase,
        None,
        cache_kind,
        None if state["use_cache"] and phase == "decode" else cache_length,
        _cache_row_token_bytes(session._cache)
        if state["use_cache"] and phase == "decode"
        else 0,
    )


def _require_same_key(sessions):
    key = _compatibility_key_locked(sessions[0])
    for session in sessions[1:]:
        if _compatibility_key_locked(session) != key:
            raise Qwen3BatchCompatibilityError(
                "Sessions differ in foundation, execution, composition, or cache semantics"
            )


def _acquire_sessions(sessions):
    participants = tuple(sessions)
    if not participants:
        raise ValueError("At least one Qwen3 session is required")
    if any(not isinstance(session, Qwen3InferenceSession) for session in participants):
        raise TypeError("Every participant must be a Qwen3InferenceSession")
    if len({id(session) for session in participants}) != len(participants):
        raise Qwen3BatchCompatibilityError("Duplicate session in batch")
    acquired = []
    try:
        for session in sorted(participants, key=id):
            if not session._lock.acquire(blocking=False):
                raise Qwen3BatchStateError("A participating session is busy")
            acquired.append(session)
            session._require_open()
        return participants
    except BaseException:
        _release_sessions(acquired)
        raise


def _release_sessions(sessions):
    for session in reversed(sessions):
        session._lock.release()


def _events_for(sessions, events):
    if events is None:
        return tuple(session._generation["cancel_event"] for session in sessions)
    if len(events) != len(sessions):
        raise ValueError("cancel_events length must match sessions")
    return tuple(events)


def _require_cancel_events(sessions, events):
    for event in _events_for(sessions, events):
        if event is not None and not callable(getattr(event, "is_set", None)):
            raise TypeError("Cancellation entries must provide is_set()")


def _validate_input_ids(session, input_ids):
    if (
        not isinstance(input_ids, Tensor)
        or input_ids.dtype != torch.long
        or input_ids.ndim != 2
        or input_ids.size(0) < 1
        or input_ids.size(1) < 1
        or input_ids.device != session.device
    ):
        raise ValueError(
            "Batched Qwen3 inputs must be nonempty device-local int64 rows"
        )
    if (input_ids < 0).any().item() or (
        input_ids >= session._model.config.vocab_size
    ).any().item():
        raise ValueError("Batched Qwen3 input token is outside the vocabulary")


def _validate_logits(logits, batch_size, expected_sequence, session):
    if (
        not isinstance(logits, Tensor)
        or logits.ndim != 3
        or logits.shape[0] != batch_size
        or logits.shape[1] < expected_sequence
        or logits.shape[2] != session._model.config.vocab_size
        or logits.dtype != next(session._model.parameters()).dtype
        or logits.device != session.device
    ):
        raise RuntimeError("Batched Qwen3 forward returned incompatible logits")


def _batch_sequence_length(session: Qwen3InferenceSession) -> int:
    """Return real tokens evaluated by the next batch forward."""
    if not session._lock.acquire(blocking=False):
        raise Qwen3BatchStateError("Qwen3 session is busy")
    try:
        session._require_open()
        state = session._generation
        if state is None:
            raise Qwen3BatchStateError("Session has no generation in progress")
        if "pending_prompt" in state:
            return int(state["pending_prompt"].shape[1])
        return (
            len(session._cache_tokens)
            if state["use_cache"]
            else len(session._history) + 1
        )
    finally:
        session._lock.release()


def _uncached_rows_forward(session: Qwen3InferenceSession, rows: Sequence[Tensor]):
    lengths = [row.numel() for row in rows]
    if not lengths or min(lengths) < 1:
        raise Qwen3BatchCompatibilityError("Uncached rows must be nonempty")
    if len(set(lengths)) == 1:
        input_ids = torch.stack(tuple(rows))
        _validate_input_ids(session, input_ids)
        return session._residency.forward(
            session, input_ids, use_cache=False, logits_to_keep=1
        )

    maximum = max(lengths)
    tokenizer = session._tokenizer
    padding_id = getattr(tokenizer, "pad_token_id", None)
    if padding_id is None:
        padding_id = getattr(session._model.config, "pad_token_id", None)
    if padding_id is None:
        padding_id = getattr(session._model.config, "eos_token_id", None)
    if isinstance(padding_id, list):
        padding_id = padding_id[0]
    padding_id = 0 if padding_id is None else int(padding_id)
    input_ids = torch.full(
        (len(rows), maximum), padding_id, dtype=torch.long, device=session.device
    )
    attention_mask = torch.zeros_like(input_ids)
    position_ids = torch.arange(maximum, device=session.device).expand(len(rows), -1)
    last_positions = torch.tensor(
        [[length - 1] for length in lengths], dtype=torch.long, device=session.device
    )
    for index, row in enumerate(rows):
        input_ids[index, : lengths[index]] = row
        attention_mask[index, : lengths[index]] = 1
    _validate_input_ids(session, input_ids)
    residency = session._residency
    if residency.per_row_logits_to_keep_supported:
        logits, cache = residency.forward(
            session,
            input_ids,
            use_cache=False,
            logits_to_keep=last_positions,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
    else:
        # shortcut: full vocabulary logits cost extra memory; upgrade when per-row indices are supported.
        logits, cache = residency.forward(
            session,
            input_ids,
            use_cache=False,
            logits_to_keep=0,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        logits = logits.gather(
            1, last_positions[..., None].expand(-1, -1, logits.shape[-1])
        )
    if logits.shape[1] != 1:
        raise RuntimeError("Qwen3 did not return one final-real-token logit row")
    return logits, cache


def _dynamic_cache_type():
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError as error:
        raise RuntimeError(
            "Transformers DynamicCache is required for cached batching"
        ) from error
    return DynamicCache


def _cache_rows(cache, expected_batch, expected_length):
    if not isinstance(cache, _dynamic_cache_type()):
        raise TypeError("Cached batching supports Transformers DynamicCache only")
    if cache.get_seq_length() != expected_length:
        raise RuntimeError(
            "DynamicCache physical length does not match expected cache length"
        )
    layers = tuple(cache)
    if not layers:
        raise RuntimeError("DynamicCache has no initialized model layers")
    for layer in layers:
        if len(layer) != 3:
            raise RuntimeError("Unsupported Transformers cache layer record")
        key, value, _window = layer
        if (
            not isinstance(key, Tensor)
            or not isinstance(value, Tensor)
            or key.ndim != 4
            or value.ndim != 4
            or key.shape[0] != expected_batch
            or value.shape[0] != expected_batch
            or key.shape[-2] != expected_length
            or value.shape[-2] != expected_length
        ):
            raise RuntimeError(
                "DynamicCache layer shape disagrees with physical length"
            )
    return layers


def _cache_row_token_bytes(cache):
    if cache is None:
        return 0
    return sum(
        (key.shape[1] * key.shape[-1] * key.element_size())
        + (value.shape[1] * value.shape[-1] * value.element_size())
        for key, value, _ in cache
    )


def _validate_session_caches(sessions):
    lengths = []
    signature = None
    for session in sessions:
        expected_length = len(session._history)
        if (
            session._cache is None
            or session._cache_revision != session._revision
            or session._cache_tokens != tuple(session._history)
            or type(session._cache) is not _dynamic_cache_type()
        ):
            raise Qwen3BatchStateError("Cached session state is stale or unsupported")
        rows = _cache_rows(session._cache, 1, expected_length)
        candidate = tuple(
            (
                tuple(key.shape[1:-2] + key.shape[-1:]),
                tuple(value.shape[1:-2] + value.shape[-1:]),
                key.dtype,
                key.device,
            )
            for key, value, _ in rows
        )
        if signature is not None and candidate != signature:
            raise Qwen3BatchCompatibilityError("DynamicCache layouts are incompatible")
        signature = candidate
        lengths.append(expected_length)
    return lengths


def _combine_caches(sessions, lengths=None):
    lengths = _validate_session_caches(sessions) if lengths is None else lengths
    maximum = max(lengths)
    rows = [tuple(session._cache) for session in sessions]
    combined_data = []
    for layer_index in range(len(rows[0])):
        layer_rows = [cache[layer_index] for cache in rows]
        windows = [layer[2] for layer in layer_rows]
        if any(not _same_window(windows[0], window) for window in windows[1:]):
            raise Qwen3BatchCompatibilityError("Cache sliding-window metadata differs")
        padded = []
        for key_index in (0, 1):
            padded.append(
                torch.cat(
                    [
                        torch.nn.functional.pad(
                            layer[key_index], (0, 0, 0, maximum - length)
                        )
                        for layer, length in zip(layer_rows, lengths, strict=True)
                    ],
                    dim=0,
                )
            )
        combined_data.append((padded[0], padded[1], windows[0]))
    cache_type = type(sessions[0]._cache)
    combined = cache_type(
        ddp_cache_data=combined_data, config=sessions[0]._model.config
    )
    if combined.get_seq_length() != maximum:
        raise RuntimeError("Staged DynamicCache has an incorrect physical length")
    return combined


def _cached_decode_mask(lengths, maximum, session):
    dtype = next(session._model.parameters()).dtype
    mask = torch.zeros(
        (len(lengths), 1, 1, maximum + 1), dtype=dtype, device=session.device
    )
    for row, length in enumerate(lengths):
        if length < maximum:
            mask[row, :, :, length:maximum] = torch.finfo(dtype).min
    return mask


def _cached_padded_prefill(session, rows):
    lengths = [row.numel() for row in rows]
    maximum = max(lengths)
    padding_id = getattr(session._tokenizer, "pad_token_id", None)
    if padding_id is None:
        padding_id = getattr(session._model.config, "pad_token_id", None)
    if isinstance(padding_id, list):
        padding_id = padding_id[0]
    if padding_id is None:
        padding_id = getattr(session._model.config, "eos_token_id", None)
    if padding_id is None:
        padding_id = 0
    if isinstance(padding_id, list):
        padding_id = padding_id[0]
    input_ids = torch.full(
        (len(rows), maximum), int(padding_id), dtype=torch.long, device=session.device
    )
    attention_mask = torch.zeros_like(input_ids)
    position_ids = torch.zeros_like(input_ids)
    for index, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        input_ids[index, :length] = row
        attention_mask[index, :length] = 1
        position_ids[index, :length] = torch.arange(length, device=session.device)
    _validate_input_ids(session, input_ids)
    final_positions = torch.tensor(
        [[length - 1] for length in lengths], dtype=torch.long, device=session.device
    )
    if session._residency.per_row_logits_to_keep_supported:
        logits_to_keep = final_positions
    else:
        logits_to_keep = 0
    logits, cache = session._residency.forward(
        session,
        input_ids,
        use_cache=True,
        logits_to_keep=logits_to_keep,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    if logits.shape[1] != 1:
        logits = logits.gather(
            1, final_positions[..., None].expand(-1, -1, logits.shape[-1])
        )
    return logits, cache


def _split_variable_cache(cache, lengths, session, *, appended_position=None):
    physical_length = cache.get_seq_length()
    layers = _cache_rows(cache, len(lengths), physical_length)
    split = []
    cache_type = type(cache)
    for row, length in enumerate(lengths):
        row_data = []
        for key, value, window in layers:
            if appended_position is None:
                selected_key = key[row : row + 1, :, :length, :]
                selected_value = value[row : row + 1, :, :length, :]
            else:
                selected_key = torch.cat(
                    (
                        key[row : row + 1, :, : length - 1, :],
                        key[
                            row : row + 1,
                            :,
                            appended_position : appended_position + 1,
                            :,
                        ],
                    ),
                    dim=-2,
                )
                selected_value = torch.cat(
                    (
                        value[row : row + 1, :, : length - 1, :],
                        value[
                            row : row + 1,
                            :,
                            appended_position : appended_position + 1,
                            :,
                        ],
                    ),
                    dim=-2,
                )
            row_data.append(
                (selected_key.contiguous(), selected_value.contiguous(), window)
            )
        child = cache_type(ddp_cache_data=row_data, config=session._model.config)
        if child.get_seq_length() != length:
            raise RuntimeError("Split DynamicCache has an incorrect logical length")
        for key, value, _ in child:
            if key.untyped_storage().nbytes() != key.numel() * key.element_size() or (
                value.untyped_storage().nbytes() != value.numel() * value.element_size()
            ):
                raise RuntimeError("Split DynamicCache retained padded storage")
        split.append(child)
    for left in range(len(split)):
        for right in range(left + 1, len(split)):
            for lkey, lvalue, _ in split[left]:
                for rkey, rvalue, _ in split[right]:
                    if (
                        lkey.untyped_storage().data_ptr()
                        == rkey.untyped_storage().data_ptr()
                        or lvalue.untyped_storage().data_ptr()
                        == rvalue.untyped_storage().data_ptr()
                    ):
                        raise RuntimeError(
                            "Split DynamicCache rows share mutable storage"
                        )
    return tuple(split)


def _same_window(left, right):
    if left is None or right is None:
        return left is right
    return torch.equal(left, right)


def _session_snapshot(session, state):
    return (
        session._history,
        session._cache,
        session._cache_tokens,
        session._cache_revision,
        session._next_logits,
        state["logits"],
        state["generated"],
        state["done_reason"],
    )


def _restore_session(session, state, snapshot):
    (
        session._history,
        session._cache,
        session._cache_tokens,
        session._cache_revision,
        session._next_logits,
        state["logits"],
        state["generated"],
        state["done_reason"],
    ) = snapshot


def _record(timings, name, started):
    if timings is not None and started is not None:
        timings[name] = timings.get(name, 0.0) + perf_counter() - started


__all__ = [
    "Qwen3BatchCompatibilityError",
    "Qwen3BatchStateError",
    "advance_generation_batch",
    "batch_compatibility_key",
    "prefill_sessions",
]
