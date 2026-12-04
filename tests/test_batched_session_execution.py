"""Feasibility and correctness tests for private equal-length session batches."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import asdict
from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file

from bananamilkshakes.core.bitnet import BitLinear, BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import (
    ARCHITECTURE,
    Foundation,
    FoundationConfig,
    TokenValidationError,
)
from bananamilkshakes.core.foundation_checkpoint import state_fingerprint
from bananamilkshakes.runtime.batched_execution import decode_sessions
from bananamilkshakes.runtime.inference import CacheState, InferenceSession


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _foundation():
    config = FoundationConfig(
        vocab_size=31,
        max_seq_len=16,
        width=8,
        heads=2,
        layers=2,
        hidden_width=12,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2202501)
        return Foundation(config).eval()


def _bitnet():
    config = BitNetConfig(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=8,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2202502)
        model = BitNetModel(config).eval()
    generator = torch.Generator().manual_seed(2202503)
    for module in model.modules():
        if isinstance(module, BitLinear):
            codes = torch.randint(
                -1,
                2,
                (module.out_features, module.in_features),
                generator=generator,
                dtype=torch.int8,
            )
            rows = module.out_features // 4
            packed = torch.zeros((rows, module.in_features), dtype=torch.uint8)
            for group in range(4):
                packed |= (codes[group * rows : (group + 1) * rows] + 1).to(
                    torch.uint8
                ) << (2 * group)
            module.weight.copy_(packed)
            module.weight_scale.fill_(0.75)
    return model


def _synthetic_adapters(tmp_path, model):
    tokenizer = tmp_path / "scheduler-tokenizer.json"
    tokenizer.write_text('{"fixture":"batched-v1"}', encoding="utf-8")
    tokenizer_sha256 = sha256(tokenizer.read_bytes()).hexdigest()
    base_sha256 = state_fingerprint(model.state_dict())
    site = "blocks.0.attention.q_proj"
    result = {}
    for name, output_row, sign in (("adapter-a", 0, 1.0), ("adapter-b", 3, -1.0)):
        first = torch.zeros((2, model.config.width), dtype=torch.float32)
        first[0, 0] = 1.0
        first[1, 1] = 1.0
        second = torch.zeros((model.config.width, 2), dtype=torch.float32)
        second[output_row, 0] = 16.0 * sign
        second[(output_row + 1) % model.config.width, 1] = 8.0 * sign
        directory = tmp_path / name
        directory.mkdir()
        weight_path = directory / "adapter.safetensors"
        save_file({f"{site}.A.weight": first, f"{site}.B.weight": second}, weight_path)
        manifest = {
            "schema_version": 1,
            "module_id": name,
            "module_version": 1,
            "module_type": "lora",
            "architecture": {"id": ARCHITECTURE, "config": asdict(model.config)},
            "base_sha256": base_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "hook_contract_version": 1,
            "weights": {
                "path": weight_path.name,
                "sha256": sha256(weight_path.read_bytes()).hexdigest(),
                "format": "safetensors",
                "dtype": "float32",
            },
            "hyperparameters": {"rank": 2, "alpha": 2.0},
            "sites": [
                {
                    "id": site,
                    "input_dim": model.config.width,
                    "output_dim": model.config.width,
                }
            ],
            "parameters": {
                f"{site}.A.weight": [2, model.config.width],
                f"{site}.B.weight": [model.config.width, 2],
            },
            "execution": "single-active",
            "cache_policy": "invalidate-on-active-change",
        }
        manifest_path = directory / "module.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result[name] = manifest_path
    return tokenizer, result


def _assert_direct_batch_forward_matches_isolated(model, tolerance=2e-5):
    """Probe public model forwards only, without touching session-private caches."""
    prompt_a = torch.tensor([[1, 3, 5]], dtype=torch.long)
    prompt_b = torch.tensor([[2, 4, 6]], dtype=torch.long)
    next_a = torch.tensor([[7]], dtype=torch.long)
    next_b = torch.tensor([[8]], dtype=torch.long)
    max_errors = []

    with torch.inference_mode():
        prefill_a, cache_a = model.forward_with_kv(prompt_a)
        prefill_b, cache_b = model.forward_with_kv(prompt_b)
        grouped_cache = tuple(
            (
                torch.cat((cache_a[layer][0], cache_b[layer][0]), dim=0),
                torch.cat((cache_a[layer][1], cache_b[layer][1]), dim=0),
            )
            for layer in range(len(cache_a))
        )
        batch_logits, batch_cache = model.forward_with_kv(
            torch.cat((next_a, next_b), dim=0), grouped_cache
        )
        isolated_logits_a, isolated_cache_a = model.forward_with_kv(next_a, cache_a)
        isolated_logits_b, isolated_cache_b = model.forward_with_kv(next_b, cache_b)

    for actual, expected in (
        (batch_logits[0:1], isolated_logits_a),
        (batch_logits[1:2], isolated_logits_b),
    ):
        max_errors.append(float((actual.float() - expected.float()).abs().max().item()))
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert len(batch_cache) == len(cache_a) == len(cache_b)
    for layer in range(len(batch_cache)):
        for value_index in (0, 1):
            for actual, expected in (
                (
                    batch_cache[layer][value_index][0:1],
                    isolated_cache_a[layer][value_index],
                ),
                (
                    batch_cache[layer][value_index][1:2],
                    isolated_cache_b[layer][value_index],
                ),
            ):
                max_errors.append(
                    float((actual.float() - expected.float()).abs().max().item())
                )
                torch.testing.assert_close(
                    actual, expected, atol=tolerance, rtol=tolerance
                )
            assert batch_cache[layer][value_index].shape[0] == 2
        assert isolated_cache_a[layer][0].shape[2] == 4
        assert isolated_cache_b[layer][1].shape[2] == 4
    assert prefill_a.shape[0] == prefill_b.shape[0] == 1
    return max(max_errors, default=0.0)


def test_foundation_forward_with_kv_supports_equal_length_batch_decode():
    _assert_direct_batch_forward_matches_isolated(_foundation())


def test_bitnet_forward_with_kv_supports_equal_length_batch_decode():
    _assert_direct_batch_forward_matches_isolated(_bitnet(), tolerance=2e-2)


def _prompt(index, length=3):
    return torch.tensor([[1 + index, 2 + index, 3 + index][:length]], dtype=torch.long)


def _assert_logits_close(actual, expected, tolerance):
    error = float((actual.float() - expected.float()).abs().max().item())
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    return error


@pytest.mark.parametrize(
    ("model_factory", "tolerance"),
    ((_foundation, 2e-5), (_bitnet, 2e-2)),
    ids=("foundation", "bitnet"),
)
@pytest.mark.parametrize("batch_size", (1, 2, 4))
def test_session_batches_match_isolated_repeated_decode_and_membership(
    model_factory, tolerance, batch_size, monkeypatch
):
    model = model_factory()
    batched_sessions = [InferenceSession(model) for _ in range(batch_size)]
    isolated_sessions = [InferenceSession(model) for _ in range(batch_size)]
    prompts = [_prompt(index) for index in range(batch_size)]
    for batched, isolated, prompt in zip(
        batched_sessions, isolated_sessions, prompts, strict=True
    ):
        batched.prefill_for_generation(prompt)
        isolated.prefill_for_generation(prompt)

    original_forward = model.forward_with_kv
    forward_calls = 0

    def count_forward(*args, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_with_kv", count_forward)
    vocab_size = model.config.vocab_size
    token_rounds = (
        torch.tensor(
            [[7 + index for index in range(batch_size)]], dtype=torch.long
        ).reshape(batch_size, 1)
        % vocab_size,
        torch.tensor(
            [[10 + index for index in range(batch_size)]], dtype=torch.long
        ).reshape(batch_size, 1)
        % vocab_size,
    )
    observed_errors = []
    for tokens in token_rounds:
        forward_calls = 0
        batch_logits = decode_sessions(batched_sessions, tokens)
        assert forward_calls == 1
        expected_logits = tuple(
            session.decode(tokens[index : index + 1])
            for index, session in enumerate(isolated_sessions)
        )
        observed_errors.extend(
            _assert_logits_close(actual, expected, tolerance)
            for actual, expected in zip(batch_logits, expected_logits, strict=True)
        )
        assert all(
            session.cached_length == 3 + len(observed_errors) // batch_size
            for session in batched_sessions
        )

    if batch_size > 1:
        batched_sessions[0].reset()
        assert batched_sessions[0].state.cache_state is CacheState.EMPTY
        subset = batched_sessions[1:]
        subset_tokens = torch.tensor(
            [[index + 3] for index in range(batch_size - 1)], dtype=torch.long
        )
        forward_calls = 0
        batch_logits = decode_sessions(subset, subset_tokens)
        assert forward_calls == 1
        isolated_logits = tuple(
            session.decode(subset_tokens[index : index + 1])
            for index, session in enumerate(isolated_sessions[1:])
        )
        observed_errors.extend(
            _assert_logits_close(actual, expected, tolerance)
            for actual, expected in zip(batch_logits, isolated_logits, strict=True)
        )
        assert batched_sessions[0].state.cache_state is CacheState.EMPTY
        assert all(session.state.cache_state is CacheState.READY for session in subset)
        assert len(
            {logits.untyped_storage().data_ptr() for logits in batch_logits}
        ) == len(subset)

    assert max(observed_errors, default=0.0) <= tolerance
    for session in (*batched_sessions, *isolated_sessions):
        session.close()


def test_incompatible_sessions_are_rejected_without_cache_changes():
    model = _foundation()
    left, right = InferenceSession(model), InferenceSession(model)
    left.prefill_for_generation(torch.tensor([[1, 2]], dtype=torch.long))
    right.prefill_for_generation(torch.tensor([[3, 4, 5]], dtype=torch.long))
    with pytest.raises(ValueError):
        decode_sessions((left, right), torch.tensor([[6], [7]], dtype=torch.long))
    assert left.state.cache_state is right.state.cache_state is CacheState.READY
    assert (left.cached_length, right.cached_length) == (2, 3)

    with pytest.raises(ValueError, match="more than once"):
        decode_sessions((left, left), torch.tensor([[6], [7]], dtype=torch.long))
    assert left.state.cache_state is CacheState.READY

    other = InferenceSession(_foundation())
    other.prefill_for_generation(torch.tensor([[3, 4]], dtype=torch.long))
    with pytest.raises(ValueError, match="exact model instance"):
        decode_sessions((left, other), torch.tensor([[6], [7]], dtype=torch.long))
    assert left.state.cache_state is other.state.cache_state is CacheState.READY

    other.close()
    with pytest.raises(RuntimeError, match="closed"):
        decode_sessions((left, other), torch.tensor([[6], [7]], dtype=torch.long))
    assert left.state.cache_state is CacheState.READY

    right.reset()
    with pytest.raises(RuntimeError, match="ready session cache"):
        decode_sessions((left, right), torch.tensor([[6], [7]], dtype=torch.long))
    assert left.state.cache_state is CacheState.READY
    assert right.state.cache_state is CacheState.EMPTY
    left.close()
    right.close()


def test_token_validation_failure_preserves_all_session_caches():
    model = _foundation()
    sessions = (InferenceSession(model), InferenceSession(model))
    for index, session in enumerate(sessions):
        session.prefill_for_generation(
            torch.tensor([[index + 1, index + 2]], dtype=torch.long)
        )
    with pytest.raises(TokenValidationError):
        decode_sessions(sessions, torch.tensor([[31], [4]], dtype=torch.long))
    assert all(session.state.cache_state is CacheState.READY for session in sessions)
    assert all(session.cached_length == 2 for session in sessions)
    with pytest.raises(TokenValidationError):
        decode_sessions(sessions, torch.tensor([[4.0], [5.0]]))
    assert all(session.state.cache_state is CacheState.READY for session in sessions)
    for session in sessions:
        session.close()


def test_changed_model_signature_invalidates_only_stale_participant():
    model = _foundation()
    stale, current = InferenceSession(model), InferenceSession(model)
    stale.prefill_for_generation(torch.tensor([[1, 2]], dtype=torch.long))
    with torch.no_grad():
        model.norm.weight.add_(0.01)
    current.prefill_for_generation(torch.tensor([[3, 4]], dtype=torch.long))

    with pytest.raises(RuntimeError, match="signature changed"):
        decode_sessions((stale, current), torch.tensor([[5], [6]], dtype=torch.long))

    assert stale.state.cache_state is CacheState.INVALIDATED
    assert current.state.cache_state is CacheState.READY
    assert current.cached_length == 2
    current.close()
    stale.close()


def test_shared_execution_failure_invalidates_every_participant(monkeypatch):
    model = _foundation()
    sessions = (InferenceSession(model), InferenceSession(model))
    for index, session in enumerate(sessions):
        session.prefill_for_generation(
            torch.tensor([[index + 1, index + 2]], dtype=torch.long)
        )

    def fail_forward(*_args, **_kwargs):
        raise RuntimeError("synthetic shared batch failure")

    monkeypatch.setattr(model, "forward_with_kv", fail_forward)
    with pytest.raises(RuntimeError, match="synthetic shared batch failure"):
        decode_sessions(sessions, torch.tensor([[4], [5]], dtype=torch.long))
    assert all(
        session.state.cache_state is CacheState.INVALIDATED for session in sessions
    )
    for session in sessions:
        session.close()


def _configure_adapter(session, manifest):
    info = session.load_adapter(manifest)
    session.attach_adapter(info.name)
    session.activate_adapter()
    return info.name


def test_equal_adapter_sessions_batch_and_different_adapters_are_rejected(tmp_path):
    model = _foundation()
    tokenizer, adapters = _synthetic_adapters(tmp_path, model)
    same = tuple(InferenceSession(model, tokenizer_path=tokenizer) for _ in range(2))
    isolated = tuple(
        InferenceSession(model, tokenizer_path=tokenizer) for _ in range(2)
    )
    prompts = (torch.tensor([[1, 3, 5]]), torch.tensor([[2, 4, 6]]))
    for session in (*same, *isolated):
        _configure_adapter(session, adapters["adapter-a"])
    for session, prompt in zip((*same, *isolated), (*prompts, *prompts), strict=True):
        session.prefill_for_generation(prompt)

    tokens = torch.tensor([[7], [8]], dtype=torch.long)
    batched_logits = decode_sessions(same, tokens)
    isolated_logits = tuple(
        session.decode(tokens[index : index + 1])
        for index, session in enumerate(isolated)
    )
    for actual, expected in zip(batched_logits, isolated_logits, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)

    different = tuple(
        InferenceSession(model, tokenizer_path=tokenizer) for _ in range(2)
    )
    for session, adapter, prompt in zip(
        different,
        (adapters["adapter-a"], adapters["adapter-b"]),
        prompts,
        strict=True,
    ):
        _configure_adapter(session, adapter)
        session.prefill_for_generation(prompt)
    with pytest.raises(ValueError, match="adapter states"):
        decode_sessions(different, tokens)
    assert all(session.state.cache_state is CacheState.READY for session in different)
    for session in (*same, *isolated, *different):
        session.close()


def _run_thread(target):
    results = []
    errors = queue.Queue()

    def run():
        try:
            results.append(target())
        except Exception as error:  # noqa: BLE001 - propagate worker exceptions to the parent test
            errors.put(error)

    worker = threading.Thread(target=run)
    worker.start()
    return worker, results, errors


def test_lock_order_releases_earlier_session_lock_when_later_is_busy(monkeypatch):
    model = _foundation()
    sessions = (InferenceSession(model), InferenceSession(model))
    for index, session in enumerate(sessions):
        session.prefill_for_generation(
            torch.tensor([[index + 1, index + 2]], dtype=torch.long)
        )
    idle, busy = sorted(sessions, key=id)
    entered = threading.Event()
    release = threading.Event()
    original_forward = model.forward_with_kv

    def block_forward(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=3):
            raise TimeoutError("blocked session forward timed out")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_with_kv", block_forward)
    worker, results, errors = _run_thread(
        lambda: busy.forward(torch.tensor([[9]], dtype=torch.long))
    )
    assert entered.wait(timeout=2)
    with pytest.raises(RuntimeError, match="busy"):
        decode_sessions((idle, busy), torch.tensor([[6], [7]], dtype=torch.long))
    # The batch attempt acquired the first lock before discovering the second
    # was busy, and must release the first lock on every failure path.
    idle.reset()
    assert idle.state.cache_state is CacheState.EMPTY
    release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    if not errors.empty():
        raise errors.get()
    assert len(results) == 1
    assert busy.state.cache_state is CacheState.READY
    for session in sessions:
        session.close()


def test_lifecycle_mutation_is_rejected_during_batched_forward(monkeypatch):
    model = _foundation()
    sessions = (InferenceSession(model), InferenceSession(model))
    for index, session in enumerate(sessions):
        session.prefill_for_generation(
            torch.tensor([[index + 1, index + 2]], dtype=torch.long)
        )
    entered = threading.Event()
    release = threading.Event()
    original_forward = model.forward_with_kv

    def block_forward(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=3):
            raise TimeoutError("blocked batch forward timed out")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_with_kv", block_forward)
    worker, results, errors = _run_thread(
        lambda: decode_sessions(sessions, torch.tensor([[6], [7]], dtype=torch.long))
    )
    assert entered.wait(timeout=2)
    with pytest.raises(RuntimeError, match="busy"):
        sessions[0].reset()
    release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    if not errors.empty():
        raise errors.get()
    assert len(results) == 1
    assert all(session.cached_length == 3 for session in sessions)
    for session in sessions:
        session.reset()
        session.close()
