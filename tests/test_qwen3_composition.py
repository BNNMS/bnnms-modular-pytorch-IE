from threading import Event, Thread

import pytest
import torch
from test_qwen3_modules import SITE, tiny_model, write_module
from torch.nn import functional as F

from bananamilkshakes.core.qwen3 import qwen3_dense_fingerprint
from bananamilkshakes.modules.qwen3_residual import (
    Qwen3ResidualDispatcher,
    module_execution,
)
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


def load_legacy(session, path, model, name="assistant", seed=11):
    checkpoint, fingerprint = write_module(path, model, name, seed=seed)
    session.load_module(checkpoint, module_id=name)
    return fingerprint


def load_named(session, path, model, name, *, parents=(), seed=11, target=SITE):
    checkpoint, fingerprint = write_module(
        path,
        model,
        name,
        fmt=2,
        parents=parents,
        seed=seed,
        targets=(target,),
    )
    session.load_module(checkpoint)
    return fingerprint


def dense_state(model):
    result = {}
    for name, parameter in model.named_parameters():
        if ".branches." in name:
            continue
        name = name.replace(".base.", ".")
        result[name] = parameter.detach().clone()
    return result


def test_parallel_same_site_branches_use_original_input_and_sorted_bf16_addition(
    tmp_path,
):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    load_named(session, tmp_path / "zeta.safetensors", model, "zeta", seed=50)
    load_named(session, tmp_path / "alpha.safetensors", model, "alpha", seed=51)
    session.replace_active_modules(("zeta", "alpha"))
    dispatcher = model.get_submodule(SITE)
    assert isinstance(dispatcher, Qwen3ResidualDispatcher)
    projection_input = torch.randn(
        1, 2, dispatcher.base.in_features, dtype=torch.bfloat16
    )
    expected = dispatcher.base(projection_input)
    # Mirror the training reference's branch operation and per-branch output cast.
    for module_id in ("alpha", "zeta"):
        branch = dispatcher.branches[module_id]
        module_input = projection_input.float()
        delta = F.linear(
            F.silu(F.linear(module_input, branch.U)) * F.linear(module_input, branch.V),
            branch.D,
        ).to(expected.dtype)
        expected = expected + delta
    with module_execution(session._owner, session._active), torch.inference_mode():
        actual = dispatcher(projection_input)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype is torch.bfloat16
    session.close()


def test_attachment_order_is_independent_and_detachment_restores_exact_logits(tmp_path):
    first_model = tiny_model(seed=22)
    second_model = tiny_model(seed=22)
    first = Qwen3InferenceSession(first_model)
    second = Qwen3InferenceSession(second_model)
    paths = {}
    for name, seed in (("alpha", 31), ("zeta", 32)):
        paths[name] = write_module(
            tmp_path / f"{name}.safetensors", first_model, name, fmt=2, seed=seed
        )[0]
    # The second model has the same foundation bytes, so the exact checkpoint identity applies.
    first.load_module(paths["zeta"])
    first.load_module(paths["alpha"])
    for name in ("alpha", "zeta"):
        second.load_module(paths[name])
    tokens = torch.tensor([[1, 2, 3]])
    baseline = first.forward(tokens)
    first.replace_active_modules(("alpha", "zeta"))
    second.replace_active_modules(("zeta", "alpha"))
    torch.testing.assert_close(
        first.forward(tokens), second.forward(tokens), rtol=0, atol=0
    )
    first.replace_active_modules(())
    torch.testing.assert_close(first.forward(tokens), baseline, rtol=0, atol=0)
    second.deactivate_module("alpha")
    assert second.active_modules == ("zeta",)
    first.close()
    second.close()


def test_loaded_and_active_registries_and_inactive_load_keep_valid_cache(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    tokens = torch.tensor([[1, 2, 3]])
    session.prefill(tokens)
    cache, revision = session._cache, session.composition_revision
    load_legacy(session, tmp_path / "assistant.safetensors", model)
    assert session.list_loaded_modules()[0].active is False
    assert session.active_modules == ()
    assert session.composition_revision == revision
    assert session._cache is cache and session.cache_is_valid
    session.activate_module("assistant")
    assert session.list_loaded_modules()[0].active is True
    assert session._cache is None and not session.cache_is_valid
    session.close()


def test_noop_activation_and_replacement_preserve_cache_and_revision(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    load_legacy(session, tmp_path / "assistant.safetensors", model)
    session.activate_module("assistant")
    session.prefill(torch.tensor([[1, 2, 3]]))
    cache, revision = session._cache, session.composition_revision
    assert session.activate_module("assistant") is False
    assert session.replace_active_modules(("assistant",)) is False
    assert session._cache is cache and session.composition_revision == revision
    session.close()


def test_atomic_composition_and_required_parent_removal(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    assistant_fp = load_legacy(session, tmp_path / "assistant.safetensors", model)
    load_named(
        session,
        tmp_path / "math.safetensors",
        model,
        "math",
        parents=({"module_id": "assistant", "fingerprint": assistant_fp},),
        seed=43,
    )
    with pytest.raises(ValueError, match="loaded dependents"):
        session.unload_module("assistant")
    session.activate_module("assistant")
    session.prefill(torch.tensor([[1, 2, 3]]))
    old_cache = session._cache
    old_revision = session.composition_revision
    with pytest.raises(ValueError, match="requires exact active parent"):
        session.replace_active_modules(("math",))
    assert session.active_modules == ("assistant",)
    assert session.composition_revision == old_revision
    assert session._cache is old_cache and session.cache_is_valid

    session.replace_active_modules(("assistant", "math"))
    assert session.active_modules == ("assistant", "math")
    assert session.composition_revision == old_revision + 1
    assert session._cache is None
    state = (session.active_modules, session.composition_revision, session._cache)
    with pytest.raises(ValueError, match="requires exact active parent"):
        session.replace_active_modules(("math",))
    assert (
        session.active_modules,
        session.composition_revision,
        session._cache,
    ) == state
    with pytest.raises(ValueError, match="unique strings"):
        session.replace_active_modules(("assistant", "assistant"))
    assert (
        session.active_modules,
        session.composition_revision,
        session._cache,
    ) == state
    with pytest.raises(ValueError, match="Deactivate"):
        session.unload_module("assistant")
    with pytest.raises(ValueError, match="requires exact active parent"):
        session.deactivate_module("assistant")
    session.close()


def test_independent_activation_unload_and_parameter_accounting(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    load_legacy(session, tmp_path / "assistant.safetensors", model)
    load_named(session, tmp_path / "other.safetensors", model, "other", seed=88)
    first, second = session.list_loaded_modules()
    assert first.tensor_payload_bytes == second.tensor_payload_bytes
    session.activate_module("assistant")
    session.activate_module("other")
    session.deactivate_module("assistant")
    assert session.active_modules == ("other",)
    revision = session.composition_revision
    session.unload_module("assistant")
    assert session.composition_revision == revision
    assert [item.module_id for item in session.list_loaded_modules()] == ["other"]
    session.close()


def test_unload_inactive_preserves_cache_and_active_revision(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    load_legacy(session, tmp_path / "assistant.safetensors", model)
    session.prefill(torch.tensor([[1, 2, 3]]))
    cache, revision = session._cache, session.composition_revision
    session.unload_module("assistant")
    assert session._cache is cache and session.cache_is_valid
    assert session.composition_revision == revision
    session.close()


def test_cached_continuation_matches_uncached_and_history_survives_composition_change(
    tmp_path,
):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    prompt = torch.tensor([[1, 2, 3]])
    session.prefill(prompt)
    cached_logits = session.continue_with(torch.tensor([[4]]))
    uncached_logits = session.forward(torch.tensor([[1, 2, 3, 4]]))[:, -1:, :]
    torch.testing.assert_close(cached_logits, uncached_logits, rtol=2e-2, atol=2e-2)

    load_legacy(session, tmp_path / "assistant.safetensors", model)
    session.activate_module("assistant")
    history = session.conversation_tokens
    assert history == (1, 2, 3, 4)
    assert not session.cache_is_valid
    seen = []
    original = session._model_call

    def observe(input_ids, **kwargs):
        seen.append(tuple(int(x) for x in input_ids[0].tolist()))
        return original(input_ids, **kwargs)

    session._model_call = observe
    session.generate(max_new_tokens=1, use_cache=True)
    assert seen[0] == history
    assert session.conversation_tokens[: len(history)] == history
    assert session.cache_is_valid
    session.close()


def test_stale_cache_rejected_and_replay_failure_keeps_history_recoverable(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    load_legacy(session, tmp_path / "assistant.safetensors", model)
    session.prefill(torch.tensor([[1, 2, 3]]))
    history = session.conversation_tokens
    session.activate_module("assistant")
    with pytest.raises(RuntimeError, match="stale"):
        session.decode(torch.tensor([[4]]))
    original = session._model_call
    failed = False

    def fail_once(input_ids, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("replay probe")
        return original(input_ids, **kwargs)

    session._model_call = fail_once
    with pytest.raises(RuntimeError, match="replay probe"):
        session.replay_history()
    assert session.conversation_tokens == history
    assert session._cache is None and not session.cache_is_valid
    session.generate(max_new_tokens=1, use_cache=True)
    assert session.cache_is_valid
    session.close()


def test_foundation_dense_weights_remain_unchanged_and_close_unwraps(tmp_path):
    model = tiny_model()
    before = dense_state(model)
    session = Qwen3InferenceSession(model)
    load_legacy(session, tmp_path / "assistant.safetensors", model)
    session.activate_module("assistant")
    session.forward(torch.tensor([[1, 2, 3]]))
    after = dense_state(model)
    assert before.keys() == after.keys()
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert qwen3_dense_fingerprint(model) == model._bnnms_foundation_fingerprint
    session.close()
    assert isinstance(model.get_submodule(SITE), torch.nn.Linear)


def test_shared_residency_allows_a_second_session_but_guards_each_session():
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    second = session._residency.create_session()
    assert second._model is session._model
    assert second._loaded is session._loaded
    entered, finish = Event(), Event()
    errors = []

    def busy_operation():
        with session._operation():
            entered.set()
            finish.wait(timeout=2)

    worker = Thread(target=busy_operation)
    worker.start()
    assert entered.wait(timeout=2)
    try:
        session.forward(torch.tensor([[1, 2]]))
    except RuntimeError as exc:
        errors.append(str(exc))
    finally:
        finish.set()
        worker.join(timeout=2)
    assert errors == ["Qwen3 inference session is busy"]
    second.close()
    session.close()


def test_external_dense_weight_mutation_is_rejected_without_rehashing(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    weight = model.get_submodule(SITE).weight
    with torch.no_grad():
        weight[0, 0].add_(1)
    with pytest.raises(RuntimeError, match="foundation changed"):
        session.forward(torch.tensor([[1, 2]]))
    session.close()


def test_uncached_sampling_and_interrupted_generation_recover_exact_history():
    model = tiny_model(seed=101)
    session = Qwen3InferenceSession(model)
    prompt = torch.tensor([[1, 2, 3]])
    sampled = session.generate(
        prompt,
        max_new_tokens=2,
        use_cache=False,
        temperature=0.8,
        top_p=0.9,
    )
    assert sampled.shape == (1, 2)
    assert session.conversation_tokens[:3] == (1, 2, 3)
    assert not session.cache_is_valid

    history = session.conversation_tokens

    def interrupt(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        session.generate(max_new_tokens=2, on_token=interrupt)
    assert len(session.conversation_tokens) == len(history) + 1
    assert session.conversation_tokens[: len(history)] == history
    assert not session.cache_is_valid
    session.generate(max_new_tokens=1, use_cache=True)
    assert session.cache_is_valid
    session.close()


def test_cooperative_generation_cancellation_stops_at_token_boundary():
    from threading import Event

    session = Qwen3InferenceSession(tiny_model(seed=104))
    cancel = Event()
    observed = []

    def cancel_after_first_token(token_id):
        observed.append(token_id)
        cancel.set()

    generated = session.generate(
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=8,
        cancel_event=cancel,
        on_token=cancel_after_first_token,
    )
    assert generated.shape == (1, 1)
    assert generated[0, 0].item() == observed[0]
    assert session.conversation_tokens[-1] == observed[0]
    session.close()


def test_context_limit_and_reformatted_full_prompt_replay():
    model = tiny_model(seed=102)
    session = Qwen3InferenceSession(model)
    first = torch.tensor([[1, 2, 3]])
    session.prefill(first)
    prior_cache = session._cache
    with pytest.raises(ValueError, match="shorter than committed"):
        session.generate(torch.tensor([[9, 8]]), max_new_tokens=0)
    assert session.conversation_tokens == tuple(first[0].tolist())
    assert session._cache is prior_cache and session.cache_is_valid
    replacement = torch.tensor([[4, 5, 6, 7]])
    session.generate(replacement, max_new_tokens=0, use_cache=True)
    assert session.conversation_tokens == tuple(replacement[0].tolist())
    assert session.cache_is_valid
    context = torch.arange(model.config.max_position_embeddings).reshape(1, -1)
    with pytest.raises(ValueError, match="context limit"):
        session.generate(context, max_new_tokens=1)
    assert session.conversation_tokens == tuple(context[0].tolist())
    session.close()


def test_next_user_turn_adds_assistant_end_marker_without_retokenizing_history():
    class Tokenizer:
        chat_template = "fixture"

        def apply_chat_template(self, messages, **kwargs):
            return torch.tensor([[5, 6]])

        def convert_tokens_to_ids(self, token):
            assert token == "<|im_end|>"
            return 13

    model = tiny_model(seed=103)
    session = Qwen3InferenceSession(model, Tokenizer())
    session.prefill(torch.tensor([[1, 2]]))
    session.continue_chat({"role": "user", "content": "next"}, max_new_tokens=0)
    assert session.conversation_tokens[:2] == (1, 2)
    assert session.conversation_tokens[2:5] == (13, 5, 6)
    session.close()
