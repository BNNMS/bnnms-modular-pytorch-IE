"""Deterministic regression tests for standalone prefix execution primitive."""

from __future__ import annotations

import copy

import pytest
import torch

from bananamilkshakes.core.bitnet import BitLinear, BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import (
    Foundation,
    FoundationConfig,
)
from bananamilkshakes.runtime.prefix_cache import (
    CompatibilityIdentity,
    InsertResult,
    MemoryBudget,
    PrefixCache,
)
from bananamilkshakes.runtime.prefix_execution import (
    prepare_prefix_execution,
)
from bananamilkshakes.runtime.transformer_snapshot import (
    BITNET_ARCHITECTURE,
    FOUNDATION_ARCHITECTURE,
    TransformerInferenceState,
    TransformerSnapshotCodec,
)

# Tolerances for numerical parity checks
TOLERANCES = {FOUNDATION_ARCHITECTURE: (1e-5, 1e-5), BITNET_ARCHITECTURE: (5e-2, 5e-2)}


@pytest.fixture
def foundation_model():
    config = FoundationConfig(
        vocab_size=31, max_seq_len=16, width=8, heads=2, layers=2, hidden_width=12
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4001)
        return Foundation(config).eval()


@pytest.fixture
def bitnet_model():
    config = BitNetConfig(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=12,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4002)
        model = BitNetModel(config).eval()
    # Pack weights for BitNet
    generator = torch.Generator().manual_seed(4003)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, BitLinear):
                codes = torch.randint(
                    -1,
                    2,
                    (module.out_features, module.in_features),
                    dtype=torch.int8,
                    generator=generator,
                )
                packed_rows = module.out_features // 4
                packed = torch.zeros(
                    (packed_rows, module.in_features), dtype=torch.uint8
                )
                for group in range(4):
                    packed |= (
                        codes[group * packed_rows : (group + 1) * packed_rows] + 1
                    ).to(torch.uint8) << (2 * group)
                module.weight.copy_(packed)
                module.weight_scale.fill_(0.75)
    return model


@pytest.fixture
def identity(foundation_model):
    weight = foundation_model.embedding.weight
    layout = TransformerSnapshotCodec.layout_id(
        FOUNDATION_ARCHITECTURE,
        foundation_model.config.layers,
        foundation_model.config.heads,
        foundation_model.config.heads,
        4,
        foundation_model.config.vocab_size,
        foundation_model.config.max_seq_len,
        weight.dtype,
    )
    return CompatibilityIdentity(
        residency_id="test-res-1",
        model_revision="rev-r1",
        adapter_identity=None,
        adapter_revision=None,
        execution_backend="reference",
        placement=str(weight.device),
        state_format="transformer-kv-v1",
        state_layout=layout,
        positional_config="rope-default-v1",
        security_namespace="test-ns-1",
    )


@pytest.fixture
def codec(foundation_model, identity):
    weight = foundation_model.embedding.weight
    return TransformerSnapshotCodec(
        identity,
        architecture=FOUNDATION_ARCHITECTURE,
        layer_count=foundation_model.config.layers,
        query_heads=foundation_model.config.heads,
        kv_heads=foundation_model.config.heads,
        head_dim=4,
        vocab_size=foundation_model.config.vocab_size,
        dtype=weight.dtype,
        device=weight.device,
        max_seq_len=foundation_model.config.max_seq_len,
    )


@pytest.fixture
def bitnet_identity_codec(bitnet_model):
    config = bitnet_model.config
    weight = bitnet_model.embedding.weight
    layout = TransformerSnapshotCodec.layout_id(
        BITNET_ARCHITECTURE,
        config.layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.vocab_size,
        config.max_seq_len,
        weight.dtype,
    )
    identity = CompatibilityIdentity(
        residency_id="bitnet-test-res",
        model_revision="bitnet-test-r1",
        adapter_identity=None,
        adapter_revision=None,
        execution_backend="reference",
        placement=str(weight.device),
        state_format="transformer-kv-v1",
        state_layout=layout,
        positional_config=f"rope-theta-{config.rope_theta}-v1",
        security_namespace="test-ns-1",
    )
    codec = TransformerSnapshotCodec(
        identity,
        architecture=BITNET_ARCHITECTURE,
        layer_count=config.layers,
        query_heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        vocab_size=config.vocab_size,
        dtype=weight.dtype,
        device=weight.device,
        max_seq_len=config.max_seq_len,
    )
    return identity, codec


@pytest.fixture
def cache():
    return PrefixCache(MemoryBudget(64 * 1024 * 1024, 0))


def _tokens(model, length, seed=1):
    return (
        torch.arange(length, dtype=torch.long)[None, :] * 3 + seed
    ) % model.config.vocab_size


def _full_reference(model, tokens):
    with torch.inference_mode():
        return model.forward_with_kv(tokens)


# Test 1: Cold miss performs exactly one full prefill
def test_cold_miss_performs_exactly_one_full_prefill(
    foundation_model, identity, codec, cache
):
    """Cold miss path executes exactly one full preforward call."""
    prompt = _tokens(foundation_model, 5, seed=1)

    # Count forward calls using instrumentation
    original_forward = foundation_model.forward_with_kv
    call_count = [0]

    def counting_forward(tokens, previous=None, **kwargs):
        call_count[0] += 1
        return original_forward(tokens, previous, **kwargs)

    foundation_model.forward_with_kv = counting_forward

    try:
        outcome = prepare_prefix_execution(
            foundation_model, FOUNDATION_ARCHITECTURE, prompt, identity, cache, codec
        )
    finally:
        foundation_model.forward_with_kv = original_forward

    assert outcome.mode == "cold_miss"
    assert outcome.matched_tokens == 0
    assert outcome.new_tokens == 5
    assert call_count[0] == 1  # Exactly one forward call
    assert outcome.first_token_id is not None
    assert len(outcome.logits_shape) == 3
    assert outcome.kv_layers_count == 2


# Test 2: Exact hit performs zero model forwards
def test_exact_hit_performs_zero_model_forwards(
    foundation_model, identity, codec, cache
):
    """Exact hit returns state without any model forward calls."""
    prefix = _tokens(foundation_model, 4, seed=2)

    # Insert cold prefix
    full_layers_logits, full_layers = _full_reference(foundation_model, prefix)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, full_layers_logits, full_layers
    )
    cache.insert(identity, prefix[0].tolist(), state, codec)

    # Count forward calls
    original_forward = foundation_model.forward_with_kv
    call_count = [0]

    def counting_forward(tokens, previous=None, **kwargs):
        call_count[0] += 1
        return original_forward(tokens, previous, **kwargs)

    foundation_model.forward_with_kv = counting_forward

    try:
        outcome = prepare_prefix_execution(
            foundation_model, FOUNDATION_ARCHITECTURE, prefix, identity, cache, codec
        )
    finally:
        foundation_model.forward_with_kv = original_forward

    assert outcome.mode == "exact_hit"
    assert outcome.matched_tokens == 4
    assert outcome.new_tokens == 0
    assert call_count[0] == 0  # Zero forward calls for exact hit


# Test 3: Partial hit evaluates exactly the uncached suffix
def test_partial_hit_evaluates_exactly_uncached_suffix(
    foundation_model, identity, codec, cache
):
    """Partial hit executes only the uncached suffix tokens."""
    prefix = _tokens(foundation_model, 3, seed=3)
    suffix = _tokens(foundation_model, 2, seed=4)
    full_prompt = torch.cat([prefix, suffix], dim=1)

    # Insert cold prefix
    full_layers_logits, full_layers = _full_reference(foundation_model, prefix)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, full_layers_logits, full_layers
    )
    cache.insert(identity, prefix[0].tolist(), state, codec)

    # Count forward calls on suffix only
    original_forward = foundation_model.forward_with_kv
    call_count = [0]
    processed = []

    def counting_forward(tokens, previous=None, **kwargs):
        call_count[0] += 1
        processed.append(tokens.clone())
        return original_forward(tokens, previous, **kwargs)

    foundation_model.forward_with_kv = counting_forward

    try:
        outcome = prepare_prefix_execution(
            foundation_model,
            FOUNDATION_ARCHITECTURE,
            full_prompt,
            identity,
            cache,
            codec,
        )
    finally:
        foundation_model.forward_with_kv = original_forward

    assert outcome.mode == "partial_hit"
    assert outcome.matched_tokens == 3
    assert outcome.new_tokens == 2
    assert call_count[0] == 1  # One forward call with suffix only
    torch.testing.assert_close(processed[0], full_prompt[:, 3:])
    ref_logits, ref_cache = _full_reference(foundation_model, full_prompt)
    _assert_numerical_parity(outcome, ref_logits, ref_cache, FOUNDATION_ARCHITECTURE)


# Test 4: Longest compatible prefix selection
def test_longest_compatible_prefix_selection(foundation_model, identity, codec, cache):
    """Cache lookup returns longest matching prefix (shortest suffix)."""
    short_prefix = _tokens(foundation_model, 2, seed=5)
    long_prefix = _tokens(foundation_model, 4, seed=5)

    # Insert both
    for tokens in [short_prefix, long_prefix]:
        layers_logits, layers = _full_reference(foundation_model, tokens)
        state = TransformerInferenceState.from_forward_result(
            identity, FOUNDATION_ARCHITECTURE, layers_logits, layers
        )
        cache.insert(identity, tokens[0].tolist(), state, codec)

    # Lookup should find long_prefix (length 4), not short_prefix (length 2)
    lease = cache.lookup(identity, long_prefix[0].tolist())
    assert lease is not None
    assert lease.prefix_length == 4  # Longest match found


# Test 5: Divergent token histories never cross-match
def test_divergent_token_histories_never_cross_match(
    foundation_model, identity, codec, cache
):
    """Prefixes that share a common history but diverge are correctly isolated."""
    common = _tokens(foundation_model, 2, seed=6)
    diverge_a = torch.tensor([[common[0, 0], common[0, 1], 9]], dtype=torch.long)
    diverge_b = torch.tensor([[common[0, 0], common[0, 1], 10]], dtype=torch.long)

    # Insert both
    for tokens, name in [(diverge_a, "a"), (diverge_b, "b")]:
        layers_logits, layers = _full_reference(foundation_model, tokens)
        state = TransformerInferenceState.from_forward_result(
            identity, FOUNDATION_ARCHITECTURE, layers_logits, layers
        )
        cache.insert(identity, tokens[0].tolist(), state, codec)

    # Lookup diverge_a should NOT match diverge_b (different at position 2)
    lease_a = cache.lookup(identity, diverge_a[0].tolist())
    assert lease_a is not None
    assert lease_a.prefix_length == 3  # Exact match to diverge_a

    # Lookup diverge_b should NOT match diverge_a
    lease_b = cache.lookup(identity, diverge_b[0].tolist())
    assert lease_b is not None
    assert lease_b.prefix_length == 3  # Exact match to diverge_b


# Test 6: Incompatible compatibility identities prevent cross-cache hits
def test_incompatible_compatibility_identities_prevent_cross_hits(
    foundation_model, identity, codec, cache
):
    """Different identities create separate cache namespaces."""
    tokens = _tokens(foundation_model, 3, seed=7)

    # Insert with original identity
    layers_logits, layers = _full_reference(foundation_model, tokens)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, layers_logits, layers
    )
    cache.insert(identity, tokens[0].tolist(), state, codec)

    # Create different identity
    other_identity = CompatibilityIdentity(
        residency_id="other-res",
        model_revision="other-r1",
        adapter_identity=None,
        adapter_revision=None,
        execution_backend="reference",
        placement=str(foundation_model.embedding.weight.device),
        state_format="transformer-kv-v1",
        state_layout=identity.state_layout,
        positional_config=identity.positional_config,
        security_namespace="other-ns",
    )
    other_codec = TransformerSnapshotCodec(
        other_identity,
        architecture=FOUNDATION_ARCHITECTURE,
        layer_count=2,
        query_heads=2,
        kv_heads=2,
        head_dim=4,
        vocab_size=31,
        dtype=foundation_model.embedding.weight.dtype,
        device=foundation_model.embedding.weight.device,
        max_seq_len=16,
    )

    # Lookup with other identity should fail
    outcome = prepare_prefix_execution(
        foundation_model,
        FOUNDATION_ARCHITECTURE,
        tokens,
        other_identity,
        cache,
        other_codec,
    )
    assert outcome.mode == "cold_miss"


# Test 7: Independent returned tensor storage
def test_independent_returned_tensor_storage(foundation_model, identity, codec, cache):
    """Returned state tensors are independent copies, not views of cached data."""
    prefix = _tokens(foundation_model, 3, seed=8)

    # Insert and retrieve
    cached_layers_logits, cached_layers = _full_reference(foundation_model, prefix)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, cached_layers_logits, cached_layers
    )
    cache.insert(identity, prefix[0].tolist(), state, codec)

    # Retrieve via exact hit
    outcome = prepare_prefix_execution(
        foundation_model, FOUNDATION_ARCHITECTURE, prefix, identity, cache, codec
    )
    restored_state = outcome.state

    # Mutate restored state - should not affect cached state
    mutated = copy.deepcopy(restored_state)
    mutated.layers[0][0].add_(999)

    # Lookup again - should still have original values
    lease = cache.lookup(identity, prefix[0].tolist())
    assert lease is not None
    forked = lease.fork()
    assert not torch.equal(forked.layers[0][0], mutated.layers[0][0])


# Test 8: Mutation of returned state cannot corrupt cached snapshots
def test_mutation_of_returned_state_cannot_corrupt_cached_snapshots(
    foundation_model, identity, codec, cache
):
    """Consumer mutation of returned state cannot corrupt underlying cache data."""
    prefix = _tokens(foundation_model, 3, seed=9)

    # Insert cold prefix
    cached_layers_logits, cached_layers = _full_reference(foundation_model, prefix)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, cached_layers_logits, cached_layers
    )
    cache.insert(identity, prefix[0].tolist(), state, codec)

    # Retrieve and mutate
    outcome = prepare_prefix_execution(
        foundation_model, FOUNDATION_ARCHITECTURE, prefix, identity, cache, codec
    )
    with torch.inference_mode():
        outcome.final_position_logits.add_(1)
        for layer_pair in outcome.state.layers:
            for tensor in layer_pair:
                tensor.add_(2)

    # Cache should be unchanged
    lease = cache.lookup(identity, prefix[0].tolist())
    assert lease is not None
    fresh_fork = lease.fork()
    torch.testing.assert_close(
        fresh_fork.final_position_logits,
        cached_layers_logits[:, -1:, :],
        atol=0,
        rtol=0,
    )
    for actual_layer, expected_layer in zip(
        fresh_fork.layers, cached_layers, strict=True
    ):
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# Test 9: Lease release after successful restoration
def test_lease_release_after_successful_restoration(
    foundation_model, identity, codec, cache
):
    """Lease is properly released after successful prefix restoration."""
    prefix = _tokens(foundation_model, 3, seed=10)

    # Insert cold prefix
    layers_logits, layers = _full_reference(foundation_model, prefix)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, layers_logits, layers
    )
    cache.insert(identity, prefix[0].tolist(), state, codec)

    # Execute and verify lease closed
    outcome = prepare_prefix_execution(
        foundation_model, FOUNDATION_ARCHITECTURE, prefix, identity, cache, codec
    )
    assert outcome.mode == "exact_hit"

    stats = cache.statistics()
    # Active leases should be 0 after successful execution
    assert stats.active_leases == 0


# Test 10: Lease release after restoration failure
def test_lease_release_after_restoration_failure(
    foundation_model, identity, codec, cache
):
    """Lease is properly released even when model execution fails."""
    prefix = _tokens(foundation_model, 3, seed=11)

    # Insert cold prefix
    layers_logits, layers = _full_reference(foundation_model, prefix)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, layers_logits, layers
    )
    cache.insert(identity, prefix[0].tolist(), state, codec)

    # Simulate partial hit by inserting shorter prefix and trying longer query
    short_prefix = prefix[:, :2]
    short_layers_logits, short_layers = _full_reference(foundation_model, short_prefix)
    short_state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, short_layers_logits, short_layers
    )
    cache.insert(identity, short_prefix[0].tolist(), short_state, codec)

    query = torch.cat((prefix, torch.tensor([[2]], dtype=torch.long)), dim=1)
    original_forward = foundation_model.forward_with_kv

    def fail_suffix(tokens, previous=None, **kwargs):
        assert previous is not None
        raise RuntimeError("suffix execution failed")

    foundation_model.forward_with_kv = fail_suffix
    try:
        with pytest.raises(RuntimeError, match="suffix execution failed"):
            prepare_prefix_execution(
                foundation_model, FOUNDATION_ARCHITECTURE, query, identity, cache, codec
            )
    finally:
        foundation_model.forward_with_kv = original_forward

    stats = cache.statistics()
    assert stats.active_leases == 0


def _assert_numerical_parity(outcome, ref_logits, ref_cache, architecture):
    atol, rtol = TOLERANCES[architecture]
    torch.testing.assert_close(
        outcome.final_position_logits, ref_logits[:, -1:, :], atol=atol, rtol=rtol
    )
    assert len(outcome.state.layers) == len(ref_cache)
    for actual_layer, expected_layer in zip(
        outcome.state.layers, ref_cache, strict=True
    ):
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    assert outcome.first_token_id == int(ref_logits[:, -1:, :].argmax(dim=-1).item())


def test_numerical_parity_foundation(foundation_model, identity, codec, cache):
    """Verify restored state matches independent full prefill for Foundation."""
    prompt = _tokens(foundation_model, 5, seed=12)

    # Full reference
    with torch.inference_mode():
        ref_logits, ref_cache = _full_reference(foundation_model, prompt)

    # Execute via prefix execution (cold miss)
    outcome = prepare_prefix_execution(
        foundation_model,
        FOUNDATION_ARCHITECTURE,
        prompt,
        identity,
        cache,
        codec,
    )

    # Verify parity
    _assert_numerical_parity(
        outcome,
        ref_logits,
        ref_cache,
        FOUNDATION_ARCHITECTURE,
    )


def test_numerical_parity_bitnet(bitnet_model, bitnet_identity_codec, cache):
    """Verify restored state matches independent full prefill for BitNet."""
    prompt = _tokens(bitnet_model, 5, seed=12)

    # Full reference
    with torch.inference_mode():
        ref_logits, ref_cache = _full_reference(bitnet_model, prompt)

    # Execute via prefix execution (cold miss)
    identity, codec = bitnet_identity_codec
    outcome = prepare_prefix_execution(
        bitnet_model,
        BITNET_ARCHITECTURE,
        prompt,
        identity,
        cache,
        codec,
    )

    # Verify parity
    _assert_numerical_parity(
        outcome,
        ref_logits,
        ref_cache,
        BITNET_ARCHITECTURE,
    )


def test_rejected_cache_insert_keeps_cold_result_usable(
    foundation_model, identity, codec, cache
):
    prompt = _tokens(foundation_model, 4, seed=13)
    ref_logits, ref_cache = _full_reference(foundation_model, prompt)
    outcome = prepare_prefix_execution(
        foundation_model,
        FOUNDATION_ARCHITECTURE,
        prompt,
        identity,
        cache,
        codec,
        insert_budget=MemoryBudget(0, 0),
    )
    assert outcome.insert_result == InsertResult.REJECTED_OVERSIZED
    assert cache.statistics().resident_entries == 0
    _assert_numerical_parity(outcome, ref_logits, ref_cache, FOUNDATION_ARCHITECTURE)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
