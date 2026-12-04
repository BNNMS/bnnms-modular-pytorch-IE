import pytest
import torch
from test_qwen3_batched_execution import _assert_close, _session_stack

from bananamilkshakes.modules.qwen3_residual import module_execution
from bananamilkshakes.runtime.qwen3_batching import (
    _uncached_rows_forward,
    advance_generation_batch,
    prefill_sessions,
)


def _distinct_prompts(batch, sizes):
    return [
        torch.tensor(
            [[(row * 3 + token + 1) % 31 for token in range(size)]],
            dtype=torch.long,
            device=batch[0].device,
        )
        for row, size in enumerate(sizes)
    ]


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("composition", [(), ("assistant",), ("assistant", "math")])
def test_variable_prefill_matches_independent_padded_qwen_reference(
    tmp_path, batch_size, composition
):
    owner, sessions, model = _session_stack(tmp_path, composition)
    batch = sessions[:batch_size]
    sizes = [2, 3, 5, 8][:batch_size]
    prompts = _distinct_prompts(batch, sizes)
    references = [owner._residency.create_session() for _ in batch]
    for session, reference, prompt in zip(batch, references, prompts, strict=True):
        reference.replace_active_modules(composition)
        session.stage_generation(prompt, max_new_tokens=2)
        reference.start_generation(prompt, max_new_tokens=2)

    width = max(sizes)
    pad_id = model.config.eos_token_id or 0
    padded = torch.full((batch_size, width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(padded)
    positions = torch.arange(width).expand(batch_size, -1)
    last = torch.tensor([[size - 1] for size in sizes])
    for index, prompt in enumerate(prompts):
        padded[index, : sizes[index]] = prompt[0].cpu()
        mask[index, : sizes[index]] = 1
    with (
        module_execution(owner._residency.execution_owner, frozenset(composition)),
        torch.inference_mode(),
    ):
        independent = model(
            input_ids=padded,
            attention_mask=mask,
            position_ids=positions,
            logits_to_keep=last,
            use_cache=False,
        ).logits

    calls = [0]
    original_forward = model.forward

    def counting_forward(*args, **kwargs):
        calls[0] += 1
        return original_forward(*args, **kwargs)

    model.forward = counting_forward
    assert prefill_sessions(batch) == (True,) * batch_size
    assert calls[0] == 1
    _assert_close(
        torch.cat([item._generation["logits"] for item in batch]), independent
    )
    for session, reference, prompt in zip(batch, references, prompts, strict=True):
        _assert_close(session._generation["logits"], reference._generation["logits"])
        assert session.conversation_tokens == tuple(prompt[0].tolist())
        assert len(session.conversation_tokens) == prompt.shape[1]

    changed_padding = padded.clone()
    changed_padding[mask == 0] = 17
    with (
        module_execution(owner._residency.execution_owner, frozenset(composition)),
        torch.inference_mode(),
    ):
        mutated = model(
            input_ids=changed_padding,
            attention_mask=mask,
            position_ids=positions,
            logits_to_keep=last,
            use_cache=False,
        ).logits
    _assert_close(independent, mutated)

    if batch_size > 1:
        order = torch.arange(batch_size - 1, -1, -1)
        with (
            module_execution(owner._residency.execution_owner, frozenset(composition)),
            torch.inference_mode(),
        ):
            permuted = model(
                input_ids=padded[order],
                attention_mask=mask[order],
                position_ids=positions[order],
                logits_to_keep=last[order],
                use_cache=False,
            ).logits
        _assert_close(independent[order], permuted)


def test_unequal_uncached_generation_advances_each_row_independently(tmp_path):
    owner, sessions, _model = _session_stack(tmp_path, ())
    batch = sessions[:3]
    prompts = _distinct_prompts(batch, [2, 5, 8])
    references = [owner._residency.create_session() for _ in batch]
    for index, (session, reference, prompt) in enumerate(
        zip(batch, references, prompts, strict=True)
    ):
        session.stage_generation(prompt, max_new_tokens=2 + index)
        reference.start_generation(prompt, max_new_tokens=2 + index)
    prefill_sessions(batch)
    live = list(range(len(batch)))
    while live:
        actual = advance_generation_batch([batch[index] for index in live])
        completed = []
        for row, index in enumerate(live):
            expected = references[index].advance_generation()
            assert actual[row].token_id == expected.token_id
            assert actual[row].finish_reason == expected.finish_reason
            assert (
                batch[index].conversation_tokens
                == references[index].conversation_tokens
            )
            assert len(batch[index].conversation_tokens) == prompts[index].shape[
                1
            ] + len(batch[index]._generation["generated"])
            if expected.done:
                completed.append(index)
        live = [index for index in live if index not in completed]


def test_cached_unequal_prefill_is_compacted_per_session(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    batch = sessions[:2]
    prompts = _distinct_prompts(batch, [2, 4])
    references = [owner._residency.create_session() for _ in batch]
    for session, reference, prompt in zip(batch, references, prompts, strict=True):
        session.stage_generation(prompt, use_cache=True)
        reference.start_generation(prompt, use_cache=True)
    assert prefill_sessions(batch) == (True, True)
    for session, reference, prompt in zip(batch, references, prompts, strict=True):
        assert session._cache.get_seq_length() == prompt.shape[1]
        assert session._cache_tokens == tuple(prompt[0].tolist())
        _assert_close(session._generation["logits"], reference._generation["logits"])
        for actual, expected in zip(session._cache, reference._cache, strict=True):
            _assert_close(actual[0], expected[0])
            _assert_close(actual[1], expected[1])
            assert actual[0].untyped_storage().nbytes() == actual[0].numel() * 2
    assert model._bnnms_foundation_fingerprint == owner._foundation_fingerprint
    for session in (*sessions, *references):
        session.close()
    owner.close()


def test_full_logit_fallback_gathers_each_rows_final_real_position(tmp_path):
    owner, sessions, model = _session_stack(tmp_path, ())
    rows = [
        torch.tensor([1, 2], dtype=torch.long),
        torch.tensor([4, 5, 6, 7], dtype=torch.long),
    ]
    owner._residency.per_row_logits_to_keep_supported = False
    actual, _ = _uncached_rows_forward(sessions[0], rows)
    expected = torch.cat(
        [model(input_ids=row[None], use_cache=False).logits[:, -1:] for row in rows]
    )
    _assert_close(actual, expected)
    for session in sessions:
        session.close()
    owner.close()
