import threading

import pytest
import torch
from test_qwen3_modules import tiny_model, write_module

from bananamilkshakes.runtime.qwen3_batching import (
    Qwen3BatchCompatibilityError,
    advance_generation_batch,
    prefill_sessions,
)
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


def _session_stack(tmp_path, composition):
    model = tiny_model(seed=710)
    owner = Qwen3InferenceSession(model)
    fingerprints = {}
    if "assistant" in composition:
        path, fingerprints["assistant"] = write_module(
            tmp_path / "assistant.safetensors", model, "assistant", seed=711
        )
        owner.load_module(path, module_id="assistant")
    if "math" in composition:
        path, _ = write_module(
            tmp_path / "math.safetensors",
            model,
            "math",
            fmt=2,
            parents=(
                {"module_id": "assistant", "fingerprint": fingerprints["assistant"]},
            ),
            seed=712,
        )
        owner.load_module(path)
    sessions = [owner._residency.create_session() for _ in range(4)]
    for session in sessions:
        session.replace_active_modules(composition)
    return owner, sessions, model


def _prompts(sessions, count):
    return [
        torch.tensor(
            [[1 + row, 4 + row, 9 + row]], dtype=torch.long, device=sessions[0].device
        )
        for row in range(count)
    ]


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.001)


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("composition", [(), ("assistant",), ("assistant", "math")])
def test_batched_prefill_and_decode_match_independent_sessions(
    tmp_path, batch_size, use_cache, composition
):
    owner, sessions, model = _session_stack(tmp_path, composition)
    batch = sessions[:batch_size]
    prompts = _prompts(batch, batch_size)
    references = [owner._residency.create_session() for _ in range(batch_size)]
    for index, (session, reference, prompt) in enumerate(
        zip(batch, references, prompts, strict=True)
    ):
        reference.replace_active_modules(composition)
        budget = 2 + index
        session._sampling_generator.manual_seed(500 + index)
        reference._sampling_generator.manual_seed(500 + index)
        session.stage_generation(prompt, max_new_tokens=budget, use_cache=use_cache)
        reference.start_generation(prompt, max_new_tokens=budget, use_cache=use_cache)

    calls = [0]
    original_forward = model.forward

    def counting_forward(*args, **kwargs):
        calls[0] += 1
        return original_forward(*args, **kwargs)

    model.forward = counting_forward
    committed = prefill_sessions(batch, [None] * batch_size)
    assert committed == (True,) * batch_size
    assert calls[0] == 1
    for session, reference in zip(batch, references, strict=True):
        _assert_close(session._generation["logits"], reference._generation["logits"])
        assert session.conversation_tokens == tuple(reference.conversation_tokens)
        if use_cache:
            assert session._cache.get_seq_length() == len(session._history)
            for actual, expected in zip(session._cache, reference._cache, strict=True):
                _assert_close(actual[0], expected[0])
                _assert_close(actual[1], expected[1])

    active = list(range(batch_size))
    while active:
        selected = [batch[index] for index in active]
        calls[0] = 0
        steps = advance_generation_batch(selected, [None] * len(selected))
        assert calls[0] <= 1
        assert len(steps) == len(active)
        completed = []
        for local_index, index in enumerate(active):
            isolated = references[index].advance_generation()
            actual = steps[local_index]
            assert not isinstance(actual, BaseException)
            assert actual.token_id == isolated.token_id
            assert actual.finish_reason == isolated.finish_reason
            _assert_close(
                batch[index]._generation["logits"],
                references[index]._generation["logits"],
            )
            if use_cache and not actual.done:
                assert (
                    batch[index]._cache.get_seq_length()
                    == references[index]._cache.get_seq_length()
                )
                for actual_layer, expected_layer in zip(
                    batch[index]._cache, references[index]._cache, strict=True
                ):
                    _assert_close(actual_layer[0], expected_layer[0])
                    _assert_close(actual_layer[1], expected_layer[1])
            if actual.done:
                completed.append(index)
        active = [index for index in active if index not in completed]

    for session in (*sessions, *references):
        if not session._closed:
            session.close()
    assert model._bnnms_foundation_fingerprint == owner._foundation_fingerprint
    owner.close()


def test_batch_cache_rows_have_independent_storage(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ())
    prompts = _prompts(sessions, 2)
    for session, prompt in zip(sessions[:2], prompts, strict=True):
        session.stage_generation(prompt, use_cache=True)
    prefill_sessions(sessions[:2])
    first, second = sessions[:2]
    for first_layer, second_layer in zip(first._cache, second._cache, strict=True):
        assert (
            first_layer[0].untyped_storage().data_ptr()
            != second_layer[0].untyped_storage().data_ptr()
        )
        assert (
            first_layer[1].untyped_storage().data_ptr()
            != second_layer[1].untyped_storage().data_ptr()
        )
    snapshot = [tensor.clone() for layer in second._cache for tensor in layer[:2]]
    for layer in first._cache:
        for tensor in layer[:2]:
            tensor.add_(1)
    for tensor, expected in zip(
        (tensor for layer in second._cache for tensor in layer[:2]),
        snapshot,
        strict=True,
    ):
        torch.testing.assert_close(tensor, expected, atol=0, rtol=0)
    for session in sessions:
        session.close()
    owner.close()


def test_incompatible_batches_are_rejected_without_state_changes(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ("assistant",))
    base = sessions[0]
    assistant = sessions[1]
    assistant.replace_active_modules(())
    for session, prompt in zip(
        (base, assistant), _prompts((base, assistant), 2), strict=True
    ):
        session.stage_generation(prompt)
    with pytest.raises(Qwen3BatchCompatibilityError):
        prefill_sessions((base, assistant))
    assert base.conversation_tokens == assistant.conversation_tokens == ()
    for session in sessions:
        session.close()
    owner.close()


def test_cancel_during_shared_prefill_does_not_commit_cancelled_row(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    batch = sessions[:2]
    events = [threading.Event(), threading.Event()]
    for session, prompt, event in zip(batch, _prompts(batch, 2), events, strict=True):
        session.stage_generation(prompt, cancel_event=event)
    event = events[0]
    original_forward = model.forward

    def cancel_during_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        event.set()
        return output

    model.forward = cancel_during_forward
    assert prefill_sessions(batch, events) == (False, True)
    assert batch[0].conversation_tokens == ()
    assert batch[0]._generation["done_reason"] == "cancelled"
    assert len(batch[1].conversation_tokens) == 3
    for session in sessions:
        session.close()
    owner.close()


def test_shared_prefill_failure_preserves_every_staged_session(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    batch = sessions[:2]
    prompts = _prompts(batch, 2)
    for session, prompt in zip(batch, prompts, strict=True):
        session.stage_generation(prompt)
    original_forward = model.forward

    def failed_forward(*args, **kwargs):
        raise RuntimeError("synthetic batch failure")

    model.forward = failed_forward
    with pytest.raises(RuntimeError, match="synthetic batch failure"):
        prefill_sessions(batch)
    for session, prompt in zip(batch, prompts, strict=True):
        assert session.conversation_tokens == ()
        assert torch.equal(session._generation["pending_prompt"], prompt)
        assert session._generation["logits"] is None
    model.forward = original_forward
    for session in sessions:
        session.close()
    owner.close()


def test_shared_decode_failure_does_not_commit_sampled_tokens(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    batch = sessions[:2]
    for session, prompt in zip(batch, _prompts(batch, 2), strict=True):
        session.stage_generation(prompt, use_cache=True)
    prefill_sessions(batch)
    histories = [session.conversation_tokens for session in batch]
    rng_states = [
        session._generation["generator"].get_state().clone() for session in batch
    ]

    def failed_forward(*_args, **_kwargs):
        raise RuntimeError("synthetic decode failure")

    model.forward = failed_forward
    with pytest.raises(RuntimeError, match="synthetic decode failure"):
        advance_generation_batch(batch)
    for session, history, rng_state in zip(batch, histories, rng_states, strict=True):
        assert session.conversation_tokens == history
        assert session._generation["generator"].get_state().equal(rng_state)
        assert session._cache_tokens == history
    for session in sessions:
        session.close()
    owner.close()


def test_unequal_uncached_lengths_and_mid_generation_composition_change(
    tmp_path,
):
    owner, sessions, _model = _session_stack(tmp_path, ("assistant",))
    first, second = sessions[:2]
    first.stage_generation(torch.tensor([[1, 2]], dtype=torch.long))
    second.stage_generation(torch.tensor([[1, 2, 3]], dtype=torch.long))
    assert prefill_sessions((first, second)) == (True, True)
    assert first.conversation_tokens == (1, 2)
    assert second.conversation_tokens == (1, 2, 3)
    first.close()
    second.close()

    stale = sessions[2]
    revision = stale.composition_revision
    stale.stage_generation(torch.tensor([[2, 4, 6]], dtype=torch.long), use_cache=True)
    prefill_sessions((stale,))
    with pytest.raises(RuntimeError, match="active generation"):
        stale.replace_active_modules(())
    assert stale.composition_revision == revision
    assert stale.cache_is_valid
    stale.close()
    sessions[3].close()
    owner.close()


def test_output_failure_is_isolated_to_its_row(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ())
    first, second = sessions[:2]
    first.stage_generation(
        torch.tensor([[1, 2, 3]], dtype=torch.long),
        on_token=lambda _token: (_ for _ in ()).throw(RuntimeError("output failed")),
    )
    seen = []
    second.stage_generation(
        torch.tensor([[3, 2, 1]], dtype=torch.long), on_token=seen.append
    )
    prefill_sessions((first, second))
    result = advance_generation_batch((first, second))
    assert isinstance(result[0], RuntimeError)
    assert result[1].token_id is not None
    assert seen == [result[1].token_id]
    assert first._generation is None
    assert len(first.conversation_tokens) == 4
    assert len(second.conversation_tokens) == 4
    first.close()
    second.close()
    for session in sessions[2:]:
        session.close()
    owner.close()


def test_stochastic_rows_keep_private_rng_progression(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ())
    batch = sessions[:2]
    references = [owner._residency.create_session() for _ in batch]
    prompts = _prompts(batch, 2)
    for index, (session, reference, prompt) in enumerate(
        zip(batch, references, prompts, strict=True)
    ):
        seed = 1200 + index
        session._sampling_generator.manual_seed(seed)
        reference._sampling_generator.manual_seed(seed)
        session.stage_generation(prompt, max_new_tokens=3, temperature=0.8, top_p=0.9)
        reference.start_generation(prompt, max_new_tokens=3, temperature=0.8, top_p=0.9)
    prefill_sessions(batch)
    for _ in range(2):
        steps = advance_generation_batch(batch)
        for session, reference, step in zip(batch, references, steps, strict=True):
            isolated = reference.advance_generation()
            assert step.token_id == isolated.token_id
            assert torch.equal(
                session._generation["generator"].get_state(),
                reference._generation["generator"].get_state(),
            )
    for session in (*sessions, *references):
        session.close()
    owner.close()


def test_early_eos_finishes_only_its_batch_row(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ())
    owner._model.config.eos_token_id = 2
    first, second = sessions[:2]
    prompts = _prompts((first, second), 2)
    for session, prompt in zip((first, second), prompts, strict=True):
        session.stage_generation(prompt, max_new_tokens=3, use_cache=True)
    prefill_sessions((first, second))
    eos = owner._model.config.eos_token_id
    forced = torch.full_like(first._generation["logits"], -1000)
    forced[..., eos] = 1000
    first._generation["logits"] = forced
    first_step, second_step = advance_generation_batch((first, second))
    assert first_step.token_id == eos and first_step.done
    assert second_step.token_id is not None and not second_step.done
    assert first._cache.get_seq_length() == len(prompts[0][0])
    assert second._cache.get_seq_length() == len(prompts[1][0]) + 1
    first.close()
    second.close()
    for session in sessions[2:]:
        session.close()
    owner.close()


def test_decode_cancellation_does_not_commit_its_row(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    first, second = sessions[:2]
    prompts = _prompts((first, second), 2)
    events = [threading.Event(), threading.Event()]
    for session, prompt, event in zip((first, second), prompts, events, strict=True):
        session.stage_generation(prompt, cancel_event=event)
    prefill_sessions((first, second), events)
    original_forward = model.forward

    def cancel_during_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        events[0].set()
        return output

    model.forward = cancel_during_forward
    before_first, before_second = first.conversation_tokens, second.conversation_tokens
    first_step, second_step = advance_generation_batch((first, second), events)
    assert first_step.finish_reason == "cancelled" and first_step.token_id is None
    assert first.conversation_tokens == before_first
    assert second.conversation_tokens == before_second + (second_step.token_id,)
    model.forward = original_forward
    for session in sessions:
        session.close()
    owner.close()
