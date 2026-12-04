import weakref
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from bananamilkshakes.core.foundation_checkpoint import load_foundation
from bananamilkshakes.modules.lora import LoRA
from bananamilkshakes.runtime.inference import (
    CacheState,
    InferenceSession,
    SessionState,
)

ROOT = Path(__file__).resolve().parent / "fixtures" / "m59_synthetic"
BASE = ROOT
RESIDUAL = ROOT
LORA = ROOT
TOKENS = torch.tensor([[0, 71, 105, 18]])


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def model():
    return load_foundation(BASE / "synthetic-foundation.safetensors")


def install(session):
    session.load_adapter("residual", RESIDUAL / "synthetic-residual.safetensors")
    session.load_adapter("lora", LORA / "synthetic-lora.json")


def test_lifecycle_and_resource_release(model):
    session = InferenceSession(model, tokenizer_path=BASE / "synthetic-tokenizer.json")
    initial = SessionState(CacheState.EMPTY, 0, None)
    assert session.state == initial
    with pytest.raises(FrozenInstanceError):
        initial.cached_length = 1
    session.reset()
    session.reset()
    with pytest.raises(RuntimeError, match="empty"):
        session.decode(TOKENS[:, :1])

    install(session)
    session.activate_adapter("lora")
    assert session.state == SessionState(CacheState.INVALIDATED, 0, "lora")
    session.prefill(TOKENS)
    key = weakref.ref(session._cache[0][0])
    branch = weakref.ref(next(iter(session._adapters._branches.values())))
    session.reset()
    assert key() is None
    assert session.state == SessionState(CacheState.EMPTY, 0, "lora")

    session.prefill(TOKENS)
    key = weakref.ref(session._cache[0][0])
    session.close()
    session.close()
    assert key() is None and branch() is None
    assert session.state == SessionState(CacheState.CLOSED, 0, None)
    assert session.list_adapters() == ()
    for operation in (
        lambda: session.forward(TOKENS),
        lambda: session.prefill(TOKENS),
        lambda: session.decode(TOKENS[:, :1]),
        lambda: session.generate(TOKENS, 1),
        lambda: session.load_adapter(LORA / "synthetic-lora.json"),
        lambda: session.attach_adapter("lora"),
        session.activate_adapter,
        session.deactivate_adapter,
        session.detach_adapter,
        session.reset,
        lambda: session.metadata,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            operation()


def test_streaming_matches_greedy_and_releases_session_lock(model):
    streamed = InferenceSession(model)
    regular = InferenceSession(model)
    expected = regular.generate(TOKENS, 4)
    actual = torch.cat([TOKENS, *streamed.generate_stream(TOKENS, 4)], dim=1)
    assert torch.equal(actual, expected)
    iterator = streamed.generate_stream(TOKENS, 4)
    next(iterator)
    iterator.close()
    assert streamed.state.cache_state is CacheState.INVALIDATED
    assert streamed.reset() is None
    streamed.close()
    regular.close()


def test_streaming_context_boundary_and_invalid_token(model):
    session = InferenceSession(model)
    with pytest.raises(ValueError, match="max_seq_len"):
        list(session.generate_stream(torch.zeros((1, 95), dtype=torch.long), 2))
    with pytest.raises(ValueError, match="Token IDs"):
        list(session.generate_stream(torch.tensor([[999]]), 1))
    session.close()


@pytest.mark.parametrize(
    "invalid",
    [
        torch.tensor([0]),
        torch.empty((1, 0), dtype=torch.long),
        torch.tensor([[-1]]),
        torch.tensor([[467]]),
        torch.tensor([[1.0]]),
    ],
)
def test_validation_preserves_ready_cache(model, invalid):
    session = InferenceSession(model)
    session.prefill(TOKENS)
    for operation in (session.prefill, session.decode):
        with pytest.raises(ValueError):
            operation(invalid)
        assert session.state == SessionState(CacheState.READY, 4, None)
    expected = session.forward(TOKENS)[:, -1:]
    session.prefill(TOKENS[:, :-1])
    logits = session.decode(TOKENS[:, -1:])
    torch.testing.assert_close(logits, expected, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("method", ["prefill", "decode", "generate", "generate_stream"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_execution_failure_retires_cache_and_recovers(model, method, failure):
    session = InferenceSession(model)
    session.prefill(TOKENS)
    key = weakref.ref(session._cache[0][0])

    def interrupt(*_):
        raise failure("interrupted")

    # Fail after earlier layers have computed their new keys and values.
    with (
        model.blocks[-1].register_forward_pre_hook(interrupt),
        pytest.raises(failure, match="interrupted"),
    ):
        if method == "generate":
            session.generate(TOKENS, 1)
        elif method == "generate_stream":
            list(session.generate_stream(TOKENS, 1))
        else:
            getattr(session, method)(TOKENS[:, :1])
    assert session.state == SessionState(CacheState.INVALIDATED, 0, None)
    assert key() is None
    with pytest.raises(RuntimeError, match="invalidated"):
        session.decode(TOKENS[:, :1])
    assert torch.equal(session.prefill(TOKENS), session.forward(TOKENS))
    assert session.cached_length == 4


def test_context_boundary_and_rope_positions(model):
    session = InferenceSession(model)
    fixture = load_file(BASE / "synthetic-foundation-logits.safetensors")
    tokens, reference = fixture["tokens_long"], fixture["logits_long"]
    full = session.prefill(tokens)
    assert torch.equal(full, reference)
    assert session.cached_length == 96
    with pytest.raises(ValueError, match="max_seq_len"):
        session.decode(tokens[:, :1])
    with pytest.raises(ValueError, match="max_seq_len"):
        session.prefill(torch.cat((tokens, tokens[:, :1]), dim=1))
    with pytest.raises(ValueError, match="max_seq_len"):
        session.generate(tokens, 1)
    assert session.cached_length == 96
    session.reset()
    first = session.prefill(tokens[:, :1])
    torch.testing.assert_close(first, reference[:, :1], atol=2e-5, rtol=1e-5)
    session.prefill(tokens[:, :-1])
    last = session.decode(tokens[:, -1:])
    torch.testing.assert_close(last, reference[:, -1:], atol=2e-5, rtol=1e-5)
    assert session.cached_length == 96


def test_interleaved_sessions_keep_owned_state_and_frozen_weights(model):
    a, b, c = (
        InferenceSession(model, tokenizer_path=BASE / "synthetic-tokenizer.json")
        for _ in range(3)
    )
    foundation = load_file(BASE / "synthetic-foundation-logits.safetensors")
    residual = load_file(RESIDUAL / "synthetic-residual-logits.safetensors")
    lora = load_file(LORA / "synthetic-lora-logits.safetensors")
    install(b)
    install(c)
    b.activate_adapter("residual")
    c.activate_adapter("lora")
    tokens = foundation["tokens"]
    assert a._model is b._model is c._model is model
    parameters = tuple(map(id, model.parameters()))
    for session, target in (
        (a, foundation["logits"]),
        (b, residual["enabled"]),
        (c, lora["enabled"]),
    ):
        assert torch.equal(session.prefill(tokens), target)
    cache_a = weakref.ref(a._cache[0][0])
    cache_b = weakref.ref(b._cache[0][0])
    cache_c = weakref.ref(c._cache[0][0])

    with patch.object(
        b, "_fingerprint", side_effect=AssertionError("no-op must not fingerprint")
    ):
        b.activate_adapter("residual")
        b.activate_adapter()
    assert cache_b() is b._cache[0][0]
    b.activate_adapter("lora")
    assert cache_b() is None and b.state.cache_state is CacheState.INVALIDATED
    assert cache_a() is a._cache[0][0] and cache_c() is c._cache[0][0]
    assert b.cached_length == 0
    with pytest.raises(RuntimeError, match="invalidated"):
        b.decode(tokens[:, :1])
    b.prefill(tokens)
    c.reset()
    assert cache_c() is None and a.cached_length == b.cached_length == 8
    c.prefill(tokens)
    a.close()
    assert cache_a() is None and b.cached_length == c.cached_length == 8
    with pytest.raises(KeyError):
        b.activate_adapter("absent")
    assert b.state == c.state == SessionState(CacheState.READY, 8, "lora")
    for _ in range(3):
        for name, fixture in (("residual", residual), ("lora", lora)):
            b.detach_adapter()
            assert b.state.cache_state is CacheState.INVALIDATED
            assert torch.equal(b.forward(tokens), foundation["logits"])
            b.attach_adapter(name)
            b.activate_adapter()
            assert torch.equal(b.prefill(tokens), fixture["enabled"])
    assert c.state == SessionState(CacheState.READY, 8, "lora")
    assert tuple(map(id, model.parameters())) == parameters
    for name, value in load_file(BASE / "synthetic-foundation.safetensors").items():
        assert torch.equal(
            model.state_dict()[name].view(torch.uint8), value.view(torch.uint8)
        )


@pytest.mark.parametrize(
    ("scale", "expected"),
    [(0.5, [[6.0, -2.0], [-7.0, 0.0]]), (2.0, [[24.0, -8.0], [-28.0, 0.0]])],
)
def test_nonunit_lora_branch_hand_calculated(scale, expected):
    # A(x) gives [2, -1] and [0, -7]. B then gives [12, -4] and [-14, 0].
    branch = LoRA(
        torch.tensor([[1.0, 2.0], [3.0, -1.0]]),
        torch.tensor([[7.0, 2.0], [-2.0, 0.0]]),
        scale,
    )
    assert torch.equal(
        branch(torch.tensor([[0.0, 1.0], [-2.0, 1.0]])), torch.tensor(expected)
    )


def test_autocast_rejection_preserves_fp32_cache(model):
    session = InferenceSession(model)
    session.prefill(TOKENS)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(ValueError, match="Autocast"),
    ):
        session.decode(TOKENS[:, :1])
    assert session.state == SessionState(CacheState.READY, 4, None)
    assert session.decode(TOKENS[:, :1]).dtype == torch.float32


@pytest.mark.parametrize("adapter", [None, "residual", "lora"])
def test_each_cache_operation_reads_one_signature(model, adapter):
    session = InferenceSession(model, tokenizer_path=BASE / "synthetic-tokenizer.json")
    try:
        if adapter is not None:
            install(session)
            session.activate_adapter(adapter)
        with patch.object(
            session, "_model_signature", wraps=session._model_signature
        ) as scan:
            session.prefill(TOKENS)
            assert scan.call_count == 1
            scan.reset_mock()
            session.decode(TOKENS[:, :1])
            assert scan.call_count == 1
            scan.reset_mock()
            session.generate(TOKENS, 3)
            assert scan.call_count == 4
    finally:
        session.close()


def test_prefill_does_not_stamp_mutated_foundation_as_current(model):
    session = InferenceSession(model)

    def mutate_after_forward(*_):
        with torch.no_grad():
            model.embedding.weight.add_(1)

    with model.norm.register_forward_hook(mutate_after_forward):
        session.prefill(TOKENS)
    assert session.state.cache_state is CacheState.INVALIDATED
    with pytest.raises(RuntimeError, match="Prefill"):
        session.decode(TOKENS[:, :1])


def test_adapter_switch_still_verifies_weight_bytes(model):
    session = InferenceSession(model, tokenizer_path=BASE / "synthetic-tokenizer.json")
    install(session)
    session.activate_adapter("residual")
    version = model.norm.weight._version
    # External .data writes bypass PyTorch's version counter. A real switch still hashes bytes.
    model.norm.weight.data.add_(1)
    assert model.norm.weight._version == version
    with pytest.raises(ValueError, match="fingerprint"):
        session.activate_adapter("lora")
    assert session.state.active_adapter == "residual"
