import pytest
import torch
from test_qwen3_batched_execution import _assert_close, _session_stack

from bananamilkshakes.runtime.qwen3_batching import (
    Qwen3BatchCompatibilityError,
    _split_variable_cache,
    advance_generation_batch,
    prefill_sessions,
)


def _prompts(batch, lengths):
    return [
        torch.tensor(
            [[(row * 7 + offset + 1) % 31 for offset in range(length)]],
            dtype=torch.long,
            device=batch[0].device,
        )
        for row, length in enumerate(lengths)
    ]


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("composition", [(), ("assistant",), ("assistant", "math")])
def test_unequal_cached_prefill_and_decode_match_isolated_sessions(
    tmp_path, batch_size, composition
):
    owner, sessions, model = _session_stack(tmp_path, composition)
    batch = sessions[:batch_size]
    lengths = [2, 5, 8, 3][:batch_size]
    prompts = _prompts(batch, lengths)
    references = [owner._residency.create_session() for _ in batch]
    for row, (session, reference, prompt) in enumerate(
        zip(batch, references, prompts, strict=True)
    ):
        reference.replace_active_modules(composition)
        for current in (session, reference):
            current._sampling_generator.manual_seed(900 + row)
        session.stage_generation(prompt, max_new_tokens=5, use_cache=True)
        reference.start_generation(prompt, max_new_tokens=5, use_cache=True)
        session._generation["stop_ids"] = set()
        reference._generation["stop_ids"] = set()

    forward_records = []
    original_forward = model.forward

    def recording_forward(*args, **kwargs):
        forward_records.append(
            (
                kwargs.get("attention_mask"),
                kwargs.get("position_ids"),
                kwargs.get("input_ids").shape,
            )
        )
        return original_forward(*args, **kwargs)

    model.forward = recording_forward
    assert prefill_sessions(batch) == (True,) * batch_size
    assert len(forward_records) == 1
    mask, positions, shape = forward_records[-1]
    assert tuple(shape) == (batch_size, max(lengths))
    assert mask.shape == shape and mask.dtype == torch.long
    assert positions.shape == shape
    assert torch.equal(mask.sum(dim=1), torch.tensor(lengths, device=mask.device))
    for session, reference, prompt in zip(batch, references, prompts, strict=True):
        assert session._cache.get_seq_length() == prompt.shape[1]
        assert session._cache_tokens == tuple(prompt[0].tolist())
        _assert_close(session._generation["logits"], reference._generation["logits"])
        for actual, expected in zip(session._cache, reference._cache, strict=True):
            _assert_close(actual[0], expected[0])
            _assert_close(actual[1], expected[1])

    for _ in range(2):
        forward_records.clear()
        committed_prefixes = [
            [
                (key.clone(), value.clone(), key.shape[-2])
                for key, value, _ in session._cache
            ]
            for session in batch
        ]
        steps = advance_generation_batch(batch)
        assert len(forward_records) == 1
        mask, positions, shape = forward_records[-1]
        assert tuple(shape) == (batch_size, 1)
        assert mask.shape == (batch_size, 1, 1, max(lengths) + 1)
        assert positions[:, 0].tolist() == lengths
        for row, length in enumerate(lengths):
            assert torch.all(mask[row, 0, 0, :length] == 0)
            assert torch.all(mask[row, 0, 0, length : max(lengths)] < 0)
            assert mask[row, 0, 0, max(lengths)] == 0
        for session, old_layers in zip(batch, committed_prefixes, strict=True):
            for (key, value, _), (old_key, old_value, old_length) in zip(
                session._cache, old_layers, strict=True
            ):
                assert torch.equal(key[:, :, :old_length, :], old_key)
                assert torch.equal(value[:, :, :old_length, :], old_value)
        for session, reference, step in zip(batch, references, steps, strict=True):
            expected = reference.advance_generation()
            assert step.token_id == expected.token_id
            assert step.finish_reason == expected.finish_reason
            assert session.conversation_tokens == reference.conversation_tokens
            if not step.done:
                assert session._cache.get_seq_length() == len(session._history)
                assert session._cache_tokens == tuple(session._history)
                _assert_close(
                    session._generation["logits"], reference._generation["logits"]
                )
                for actual, expected_layer in zip(
                    session._cache, reference._cache, strict=True
                ):
                    _assert_close(actual[0], expected_layer[0])
                    _assert_close(actual[1], expected_layer[1])
                    assert actual[0].untyped_storage().nbytes() == actual[0].numel() * 2
                    assert actual[1].untyped_storage().nbytes() == actual[1].numel() * 2
        lengths = [length + 1 for length in lengths]

    for session, reference in zip(batch, references, strict=True):
        session.close()
        reference.close()
    for session in sessions[batch_size:]:
        session.close()
    assert model._bnnms_foundation_fingerprint == owner._foundation_fingerprint
    owner.close()


def test_cached_prefill_ignores_mutated_padding_and_keeps_real_positions(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    lengths = [2, 4]
    ids = torch.tensor([[1, 2, 0, 0], [4, 5, 6, 7]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.long)
    positions = torch.tensor([[0, 1, 0, 0], [0, 1, 2, 3]], dtype=torch.long)
    final = torch.tensor([[1], [3]], dtype=torch.long)
    changed = ids.clone()
    changed[mask == 0] = 17
    output = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=positions,
        logits_to_keep=final,
        use_cache=True,
    )
    mutated = model(
        input_ids=changed,
        attention_mask=mask,
        position_ids=positions,
        logits_to_keep=final,
        use_cache=True,
    )
    _assert_close(output.logits, mutated.logits)
    split = _split_variable_cache(output.cache, lengths, sessions[0])
    split_mutated = _split_variable_cache(mutated.cache, lengths, sessions[0])
    for cache, other, length in zip(split, split_mutated, lengths, strict=True):
        assert cache.get_seq_length() == length
        for layer, other_layer in zip(cache, other, strict=True):
            _assert_close(layer[0], other_layer[0])
            _assert_close(layer[1], other_layer[1])
    for session in sessions:
        session.close()
    owner.close()


def test_cached_variable_batch_row_permutation_preserves_each_session(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ("assistant",))
    original, permuted = sessions[:2], sessions[2:]
    prompts = _prompts(original, [2, 5])
    for session, prompt in zip(original, prompts, strict=True):
        session.replace_active_modules(("assistant",))
        session.stage_generation(prompt, use_cache=True)
    for session, prompt in zip(permuted, reversed(prompts), strict=True):
        session.replace_active_modules(("assistant",))
        session.stage_generation(prompt, use_cache=True)
    prefill_sessions(original)
    prefill_sessions(permuted)
    for left, right in zip(original, reversed(permuted), strict=True):
        _assert_close(left._generation["logits"], right._generation["logits"])
        for left_layer, right_layer in zip(left._cache, right._cache, strict=True):
            _assert_close(left_layer[0], right_layer[0])
            _assert_close(left_layer[1], right_layer[1])
    for session in sessions:
        session.close()
    owner.close()


def test_cached_and_uncached_sessions_cannot_share_a_forward(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ())
    first, second = sessions[:2]
    first.stage_generation(torch.tensor([[1, 2]], dtype=torch.long), use_cache=True)
    second.stage_generation(
        torch.tensor([[4, 5, 6]], dtype=torch.long), use_cache=False
    )
    with pytest.raises(Qwen3BatchCompatibilityError):
        prefill_sessions((first, second))
    assert first.conversation_tokens == second.conversation_tokens == ()
    assert "pending_prompt" in first._generation
    assert "pending_prompt" in second._generation
    assert first._cache is second._cache is None
    for session in sessions:
        session.close()
    owner.close()


def test_variable_cached_decode_failure_rolls_back_every_session(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    batch = sessions[:2]
    for session, prompt in zip(batch, _prompts(batch, [2, 5]), strict=True):
        session.stage_generation(prompt, max_new_tokens=5, use_cache=True)
        session._generation["stop_ids"] = set()
    prefill_sessions(batch)
    before = [
        (
            session._history.copy(),
            session._cache,
            tuple((key.clone(), value.clone()) for key, value, _ in session._cache),
            session._generation["logits"].clone(),
            session._sampling_generator.get_state().clone(),
        )
        for session in batch
    ]
    original_forward = model.forward

    def failed_forward(*args, **kwargs):
        raise RuntimeError("synthetic shared forward failure")

    model.forward = failed_forward
    with pytest.raises(RuntimeError, match="synthetic shared forward failure"):
        advance_generation_batch(batch)
    model.forward = original_forward
    for session, snapshot in zip(batch, before, strict=True):
        history, cache, tensors, logits, rng = snapshot
        assert session._history == history
        assert session._cache is cache
        assert torch.equal(session._generation["logits"], logits)
        assert torch.equal(session._sampling_generator.get_state(), rng)
        for layer, (key, value) in zip(session._cache, tensors, strict=True):
            assert torch.equal(layer[0], key)
            assert torch.equal(layer[1], value)
    for session in sessions:
        session.close()
    owner.close()
