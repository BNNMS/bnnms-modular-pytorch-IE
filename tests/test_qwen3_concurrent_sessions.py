import pytest
import torch
from test_qwen3_modules import SITE, tiny_model, write_module

from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


def _tokens(session):
    return torch.tensor([[2, 4, 6]], dtype=torch.long, device=session.device)


def _collect(session):
    values = []
    while True:
        step = session.advance_generation()
        if step.token_id is not None:
            values.append(step.token_id)
        if step.done:
            return values


def test_sessions_share_foundation_and_module_storage_but_not_composition(tmp_path):
    model = tiny_model(seed=301)
    base = Qwen3InferenceSession(model)
    checkpoint, _ = write_module(tmp_path / "assistant.safetensors", model, "assistant")
    base.load_module(checkpoint, module_id="assistant")
    assistant = base._residency.create_session()
    assert assistant._model is base._model
    assert assistant._loaded is base._loaded
    assistant.activate_module("assistant")
    tokens = _tokens(base)
    dense = base.forward(tokens)
    modular = assistant.forward(tokens)
    torch.testing.assert_close(base.forward(tokens), dense, rtol=0, atol=0)
    assert not torch.equal(dense, modular)
    assert base.active_modules == ()
    assert assistant.active_modules == ("assistant",)
    assistant.close()
    base.close()


def test_greedy_interleaving_matches_isolated_sessions(tmp_path):
    model = tiny_model(seed=302)
    foundation = Qwen3InferenceSession(model)
    checkpoint, _ = write_module(tmp_path / "assistant.safetensors", model, "assistant")
    foundation.load_module(checkpoint, module_id="assistant")
    isolated_base = foundation._residency.create_session()
    isolated_assistant = foundation._residency.create_session()
    isolated_assistant.activate_module("assistant")
    tokens = _tokens(foundation)
    expected_base = isolated_base.generate(tokens, max_new_tokens=4).tolist()[0]
    expected_assistant = isolated_assistant.generate(tokens, max_new_tokens=4).tolist()[
        0
    ]

    base = foundation._residency.create_session()
    assistant = foundation._residency.create_session()
    assistant.activate_module("assistant")
    base.start_generation(tokens, max_new_tokens=4)
    assistant.start_generation(tokens, max_new_tokens=4)
    actual_base, actual_assistant = [], []
    active = [base, assistant]
    outputs = [actual_base, actual_assistant]
    while active:
        for session in tuple(active):
            index = 0 if session is base else 1
            step = session.advance_generation()
            if step.token_id is not None:
                outputs[index].append(step.token_id)
            if step.done:
                active.remove(session)
    assert actual_base == expected_base
    assert actual_assistant == expected_assistant
    for session in (isolated_base, isolated_assistant, base, assistant):
        session.close()
    foundation.close()


def test_session_sampling_generators_are_independent_when_interleaved():
    model = tiny_model(seed=303)
    owner = Qwen3InferenceSession(model)
    first = owner._residency.create_session()
    second = owner._residency.create_session()
    first_seed, second_seed = 8102, 9917
    first_generator = torch.Generator(device=first.device).manual_seed(first_seed)
    second_generator = torch.Generator(device=second.device).manual_seed(second_seed)
    first.start_generation(
        _tokens(first), max_new_tokens=5, temperature=1.0, _generator=first_generator
    )
    second.start_generation(
        _tokens(second), max_new_tokens=5, temperature=1.0, _generator=second_generator
    )
    first_out, second_out = [], []
    active = [first, second]
    while active:
        for session in tuple(active):
            step = session.advance_generation()
            if step.token_id is not None:
                (first_out if session is first else second_out).append(step.token_id)
            if step.done:
                active.remove(session)

    isolated_first = owner._residency.create_session()
    isolated_second = owner._residency.create_session()
    isolated_first.start_generation(
        _tokens(isolated_first),
        max_new_tokens=5,
        temperature=1.0,
        _generator=torch.Generator(device=isolated_first.device).manual_seed(
            first_seed
        ),
    )
    isolated_second.start_generation(
        _tokens(isolated_second),
        max_new_tokens=5,
        temperature=1.0,
        _generator=torch.Generator(device=isolated_second.device).manual_seed(
            second_seed
        ),
    )
    assert first_out == _collect(isolated_first)
    assert second_out == _collect(isolated_second)
    for session in (first, second, isolated_first, isolated_second, owner):
        session.close()


def test_foundation_only_forward_after_modular_forward_isolated(tmp_path):
    model = tiny_model(seed=304)
    base = Qwen3InferenceSession(model)
    checkpoint, _ = write_module(tmp_path / "assistant.safetensors", model, "assistant")
    base.load_module(checkpoint, module_id="assistant")
    modular = base._residency.create_session()
    modular.activate_module("assistant")
    tokens = _tokens(base)
    baseline = base.forward(tokens)
    modular.forward(tokens)
    torch.testing.assert_close(base.forward(tokens), baseline, rtol=0, atol=0)
    assert SITE in base._model._bnnms_qwen3_residency.loaded["assistant"].targets
    modular.close()
    base.close()


def test_module_cannot_unload_while_another_session_uses_it(tmp_path):
    model = tiny_model(seed=305)
    base = Qwen3InferenceSession(model)
    checkpoint, _ = write_module(tmp_path / "assistant.safetensors", model, "assistant")
    base.load_module(checkpoint, module_id="assistant")
    child = base._residency.create_session()
    child.activate_module("assistant")
    with pytest.raises(ValueError, match="every session"):
        base.unload_module("assistant")
    child.close()
    base.unload_module("assistant")
    assert base.list_loaded_modules() == ()
    base.close()


def test_conversation_history_and_experimental_cache_are_session_owned():
    owner = Qwen3InferenceSession(tiny_model(seed=307))
    first = owner._residency.create_session()
    second = owner._residency.create_session()
    first.prefill(torch.tensor([[2, 4]]))
    second.prefill(torch.tensor([[3, 5, 7]]))
    first_cache = first._cache
    second_cache = second._cache
    assert first.conversation_tokens == (2, 4)
    assert second.conversation_tokens == (3, 5, 7)
    assert first_cache is not second_cache
    first.reset()
    assert first.conversation_tokens == ()
    assert second.conversation_tokens == (3, 5, 7)
    assert second.cache_is_valid
    first.close()
    second.close()
    owner.close()


def test_failed_forward_does_not_leak_composition_to_next_session(tmp_path):
    model = tiny_model(seed=306)
    base = Qwen3InferenceSession(model)
    checkpoint, _ = write_module(tmp_path / "assistant.safetensors", model, "assistant")
    base.load_module(checkpoint, module_id="assistant")
    modular = base._residency.create_session()
    modular.activate_module("assistant")
    tokens = _tokens(base)
    expected = base.forward(tokens)
    original = model.forward
    fail = True

    def fail_after_dispatch(*args, **kwargs):
        nonlocal fail
        output = original(*args, **kwargs)
        if fail:
            fail = False
            raise RuntimeError("fixture failure after dispatch")
        return output

    model.forward = fail_after_dispatch
    with pytest.raises(RuntimeError, match="fixture failure"):
        modular.forward(tokens)
    torch.testing.assert_close(base.forward(tokens), expected, rtol=0, atol=0)
    modular.close()
    base.close()
