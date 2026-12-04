"""CPU qualification for the concrete Foundation/BitNet state codec."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from bananamilkshakes.core.bitnet import BitLinear, BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import (
    Foundation,
    FoundationConfig,
    attachment_sites,
)
from bananamilkshakes.core.foundation_checkpoint import load_foundation
from bananamilkshakes.runtime.prefix_cache import (
    CompatibilityIdentity,
    InsertResult,
    MemoryBudget,
    MemoryUsage,
    OpaqueSnapshot,
    PrefixCache,
)
from bananamilkshakes.runtime.transformer_snapshot import (
    BITNET_ARCHITECTURE,
    FOUNDATION_ARCHITECTURE,
    TRANSFORMER_STATE_FORMAT,
    TransformerInferenceState,
    TransformerSnapshotCodec,
)

TOLERANCES = {FOUNDATION_ARCHITECTURE: (1e-5, 1e-5), BITNET_ARCHITECTURE: (5e-2, 5e-2)}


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
        torch.manual_seed(260401)
        return Foundation(config).eval()


def _bitnet():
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
        torch.manual_seed(260402)
        model = BitNetModel(config).eval()
    generator = torch.Generator().manual_seed(260403)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, BitLinear):
                codes = torch.randint(
                    -1,
                    2,
                    (module.out_features, module.in_features),
                    generator=generator,
                    dtype=torch.int8,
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


def _model(architecture):
    return _foundation() if architecture == FOUNDATION_ARCHITECTURE else _bitnet()


def _codec_for(model, architecture, *, identity_overrides=None):
    if architecture == FOUNDATION_ARCHITECTURE:
        config = model.config
        query_heads = kv_heads = config.heads
        head_dim = config.width // config.heads
        layer_count = config.layers
        max_seq_len = config.max_seq_len
        weight = model.embedding.weight
    else:
        config = model.config
        query_heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        layer_count = config.layers
        max_seq_len = config.max_seq_len
        weight = model.embed_tokens.weight
    layout = TransformerSnapshotCodec.layout_id(
        architecture,
        layer_count,
        query_heads,
        kv_heads,
        head_dim,
        config.vocab_size,
        max_seq_len,
        weight.dtype,
    )
    identity_values = {
        "residency_id": "local-residency-1",
        "model_revision": "checkpoint-revision-r1",
        "adapter_identity": None,
        "adapter_revision": None,
        "execution_backend": "reference",
        "placement": str(weight.device),
        "state_format": TRANSFORMER_STATE_FORMAT,
        "state_layout": layout,
        "positional_config": "rope-config-r1",
        "security_namespace": "test-project",
    }
    if identity_overrides:
        identity_values.update(identity_overrides)
    identity = CompatibilityIdentity(**identity_values)
    codec = TransformerSnapshotCodec(
        identity,
        architecture=architecture,
        layer_count=layer_count,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=config.vocab_size,
        dtype=weight.dtype,
        device=weight.device,
        max_seq_len=max_seq_len,
    )
    return identity, codec


def _tokens(model, length, seed=1):
    return (
        torch.arange(length, dtype=torch.long)[None, :] * 3 + seed
    ) % model.config.vocab_size


def _state_from_tokens(model, identity, architecture, tokens):
    logits, layers = model.forward_with_kv(tokens)
    return (
        TransformerInferenceState.from_forward_result(
            identity, architecture, logits, layers
        ),
        logits,
        layers,
    )


def _assert_layers_exact(actual, expected):
    assert len(actual) == len(expected)
    for actual_layer, expected_layer in zip(actual, expected, strict=True):
        for actual_tensor, expected_tensor in zip(
            actual_layer, expected_layer, strict=True
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, atol=0, rtol=0)


def _view_span_bytes(tensor):
    extent = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return (extent + 1) * tensor.element_size()


@pytest.fixture(scope="module", autouse=True)
def _single_threaded_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize(
    "architecture",
    [FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE],
)
def test_capture_and_fork_preserve_values_metadata_and_isolation(architecture):
    model = _model(architecture)
    identity, codec = _codec_for(model, architecture)
    tokens = _tokens(model, length=6, seed=2)
    with torch.inference_mode():
        state, full_logits, full_layers = _state_from_tokens(
            model, identity, architecture, tokens
        )
        expected_layers = tuple(
            tuple(t.clone() for t in layer) for layer in full_layers
        )
        expected_logits = state.final_position_logits.clone()
        snapshot = codec.capture(state)
        metadata = codec.metadata(snapshot)
        assert isinstance(snapshot, OpaqueSnapshot)
        assert metadata.identity == identity
        assert metadata.architecture == architecture
        assert metadata.prefix_length == tokens.size(1)
        assert metadata.batch_size == 1
        assert metadata.final_logits_stored
        expected_weight = (
            model.embedding.weight
            if architecture == FOUNDATION_ARCHITECTURE
            else model.embed_tokens.weight
        )
        assert metadata.dtype == expected_weight.dtype
        assert metadata.device == expected_weight.device
        assert metadata.kv_heads == (
            2 if architecture == FOUNDATION_ARCHITECTURE else 1
        )
        assert codec.accounted_bytes(snapshot) == codec.reservation_bytes(state)

        # Caller mutation after capture cannot change the immutable snapshot.
        for layer in state.layers:
            for tensor in layer:
                tensor.add_(1)
        state.final_position_logits.add_(1)

        first = codec.fork(snapshot)
        second = codec.fork(snapshot)
        _assert_layers_exact(first.layers, expected_layers)
        _assert_layers_exact(second.layers, expected_layers)
        torch.testing.assert_close(
            first.final_position_logits, expected_logits, atol=0, rtol=0
        )
        torch.testing.assert_close(
            second.final_position_logits, expected_logits, atol=0, rtol=0
        )

        # Forks are independent from the snapshot and from each other.
        first.layers[0][0].add_(2)
        first.final_position_logits.sub_(3)
        _assert_layers_exact(second.layers, expected_layers)
        torch.testing.assert_close(
            second.final_position_logits, expected_logits, atol=0, rtol=0
        )
        assert first.layers[0][0].untyped_storage().data_ptr() != (
            second.layers[0][0].untyped_storage().data_ptr()
        )

        codec.release(snapshot)
        codec.release(snapshot)
        with pytest.raises(RuntimeError, match="released"):
            codec.fork(snapshot)
        with pytest.raises(RuntimeError, match="released"):
            codec.accounted_bytes(snapshot)
        assert full_logits.shape == (1, tokens.size(1), model.config.vocab_size)


def test_compact_bitnet_gqa_layout_is_retained():
    model = _bitnet()
    identity, codec = _codec_for(model, BITNET_ARCHITECTURE)
    tokens = _tokens(model, length=5, seed=3)
    with torch.inference_mode():
        state, _, _ = _state_from_tokens(model, identity, BITNET_ARCHITECTURE, tokens)
        snapshot = codec.capture(state)
        forked = codec.fork(snapshot)
    assert model.config.num_attention_heads > model.config.num_key_value_heads
    assert all(
        key.shape[1] == value.shape[1] == model.config.num_key_value_heads
        for key, value in forked.layers
    )
    assert all(key.shape[2] == tokens.size(1) for key, _ in forked.layers)
    codec.release(snapshot)


@pytest.mark.parametrize(
    "architecture",
    [FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE],
)
def test_noncontiguous_tensor_strides_and_values_survive_capture_and_fork(
    architecture,
):
    model = _model(architecture)
    identity, codec = _codec_for(model, architecture)
    tokens = _tokens(model, length=5, seed=4)
    with torch.inference_mode():
        _, source_layers = model.forward_with_kv(tokens)
        noncontiguous_layers = []
        for key, value in source_layers:
            key_backing = torch.zeros(
                (*key.shape[:-1], key.shape[-1] * 2), dtype=key.dtype
            )
            value_backing = torch.zeros(
                (*value.shape[:-1], value.shape[-1] * 2), dtype=value.dtype
            )
            key_backing[..., ::2].copy_(key)
            value_backing[..., ::2].copy_(value)
            noncontiguous_layers.append(
                (key_backing[..., ::2], value_backing[..., ::2])
            )
        logits_full = model.forward_with_kv(tokens)[0]
        logits_backing = torch.zeros(
            (1, 1, model.config.vocab_size * 2), dtype=logits_full.dtype
        )
        logits_backing[..., ::2].copy_(logits_full[:, -1:, :])
        logits_view = logits_backing[..., ::2]
        state = TransformerInferenceState(
            identity, architecture, tuple(noncontiguous_layers), logits_view
        )
        assert any(
            not tensor.is_contiguous() for pair in state.layers for tensor in pair
        )
        snapshot = codec.capture(state)
        forked = codec.fork(snapshot)

    for source_layer, fork_layer in zip(state.layers, forked.layers, strict=True):
        for source, copied in zip(source_layer, fork_layer, strict=True):
            assert copied.stride() == source.stride()
            torch.testing.assert_close(copied, source, atol=0, rtol=0)
    assert forked.final_position_logits.stride() == state.final_position_logits.stride()
    torch.testing.assert_close(
        forked.final_position_logits, state.final_position_logits, atol=0, rtol=0
    )
    codec.release(snapshot)


@pytest.mark.parametrize(
    "architecture",
    [FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE],
)
def test_shared_backing_storage_is_copied_and_accounted_once_per_snapshot(
    architecture,
):
    model = _model(architecture)
    identity, codec = _codec_for(model, architecture)
    prefix = 4
    if architecture == FOUNDATION_ARCHITECTURE:
        heads = model.config.heads
        head_dim = model.config.width // model.config.heads
        weight = model.embedding.weight
    else:
        heads = model.config.num_key_value_heads
        head_dim = model.config.head_dim
        weight = model.embed_tokens.weight
    shared = torch.arange(heads * prefix * head_dim).to(weight.dtype)
    shared = shared.reshape(1, heads, prefix, head_dim)
    logits = torch.arange(model.config.vocab_size).reshape(1, 1, -1)
    logits = logits.to(weight.dtype)
    shared_layers = tuple((shared, shared) for _ in range(model.config.layers))
    state = TransformerInferenceState(identity, architecture, shared_layers, logits)

    reservation = codec.reservation_bytes(state)
    expected_bytes = (
        shared.untyped_storage().nbytes() + logits.untyped_storage().nbytes()
    )
    assert reservation == MemoryUsage(cpu_bytes=expected_bytes, gpu_bytes=0)
    snapshot = codec.capture(state)
    assert codec.accounted_bytes(snapshot) == reservation

    first = codec.fork(snapshot)
    second = codec.fork(snapshot)
    first_ptr = first.layers[0][0].untyped_storage().data_ptr()
    assert first_ptr == first.layers[0][1].untyped_storage().data_ptr()
    assert first_ptr == first.layers[1][0].untyped_storage().data_ptr()
    assert first_ptr != shared.untyped_storage().data_ptr()
    assert first_ptr != second.layers[0][0].untyped_storage().data_ptr()
    with torch.no_grad():
        first.layers[0][0].add_(1)
    torch.testing.assert_close(second.layers[0][0], shared, atol=0, rtol=0)
    codec.release(snapshot)


@pytest.mark.parametrize(
    "architecture",
    [FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE],
)
@pytest.mark.parametrize("prefix_length,suffix_length", [(1, 1), (3, 4), (5, 2)])
def test_prefix_cache_exact_partial_lookup_leases_and_suffix_parity(
    architecture, prefix_length, suffix_length
):
    model = _model(architecture)
    identity, codec = _codec_for(model, architecture)
    tokens = _tokens(
        model, length=prefix_length + suffix_length, seed=prefix_length + suffix_length
    )
    prefix = tokens[:, :prefix_length]
    suffix = tokens[:, prefix_length:]
    budget = MemoryBudget(cpu_bytes=64 * 1024 * 1024, gpu_bytes=0)
    cache = PrefixCache(budget)

    with torch.inference_mode():
        full_logits, full_layers = model.forward_with_kv(tokens)
        prefix_state, prefix_logits, _ = _state_from_tokens(
            model, identity, architecture, prefix
        )
        result = cache.insert(identity, prefix[0].tolist(), prefix_state, codec)
        assert result is InsertResult.INSERTED

        partial_lease = cache.lookup(identity, tokens[0].tolist())
        assert partial_lease is not None
        assert partial_lease.prefix_length == prefix_length
        restored = partial_lease.fork()
        suffix_logits, suffix_layers = model.forward_with_kv(suffix, restored.layers)
        torch.testing.assert_close(
            suffix_logits,
            full_logits[:, prefix_length:, :],
            atol=TOLERANCES[architecture][0],
            rtol=TOLERANCES[architecture][1],
        )
        for actual_layer, expected_layer in zip(
            suffix_layers, full_layers, strict=True
        ):
            for actual, expected in zip(actual_layer, expected_layer, strict=True):
                torch.testing.assert_close(
                    actual,
                    expected,
                    atol=TOLERANCES[architecture][0],
                    rtol=TOLERANCES[architecture][1],
                )
        partial_lease.close()

        exact_lease = cache.lookup(identity, prefix[0].tolist())
        assert exact_lease is not None
        exact_state = exact_lease.fork()
        torch.testing.assert_close(
            exact_state.final_position_logits,
            prefix_logits[:, -1:, :],
            atol=0,
            rtol=0,
        )
        expected_next = prefix_logits[:, -1:, :].argmax(dim=-1)
        actual_next = exact_state.final_position_logits.argmax(dim=-1)
        assert torch.equal(actual_next, expected_next)
        exact_lease.close()
    assert cache.statistics().active_leases == 0
    assert cache.invalidate_identity(identity) == 1
    assert cache.statistics().resident_bytes == MemoryUsage()


def test_identity_metadata_prevents_adapter_backend_and_placement_cross_hits():
    model = _foundation()
    generator = torch.Generator().manual_seed(260404)
    adapters = {}
    for site in attachment_sites(model.config):
        branch = nn.Linear(model.config.width, model.config.width, bias=False)
        with torch.no_grad():
            branch.weight.normal_(generator=generator, std=0.02)
        adapters[site] = branch
    identity, codec = _codec_for(
        model,
        FOUNDATION_ARCHITECTURE,
        identity_overrides={
            "adapter_identity": "adapter-A",
            "adapter_revision": "adapter-r3",
            "execution_backend": "cpu-reference",
            "placement": "cpu",
        },
    )
    tokens = _tokens(model, length=4)
    logits, layers = model.forward_with_kv(tokens, adapters=adapters)
    state = TransformerInferenceState.from_forward_result(
        identity, FOUNDATION_ARCHITECTURE, logits, layers
    )
    cache = PrefixCache(MemoryBudget(8 * 1024 * 1024, 0))
    assert (
        cache.insert(identity, tokens[0].tolist(), state, codec)
        is InsertResult.INSERTED
    )

    for changes in (
        {"adapter_identity": "adapter-B", "adapter_revision": "adapter-r3"},
        {"adapter_identity": "adapter-A", "adapter_revision": "adapter-r4"},
        {"execution_backend": "packed"},
        {"placement": "cpu-other"},
        {
            "state_layout": TransformerSnapshotCodec.layout_id(
                FOUNDATION_ARCHITECTURE,
                model.config.layers,
                model.config.heads,
                model.config.heads,
                model.config.width // model.config.heads,
                model.config.vocab_size,
                model.config.max_seq_len,
                torch.float64,
            )
        },
        {"positional_config": "rope-other"},
        {"security_namespace": "different-project"},
    ):
        mismatched = CompatibilityIdentity(**{**identity.__dict__, **changes})
        assert cache.lookup(mismatched, tokens[0].tolist()) is None
    valid_lease = cache.lookup(identity, tokens[0].tolist())
    assert valid_lease is not None
    valid_lease.close()


@pytest.mark.parametrize(
    "architecture",
    [FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE],
)
def test_invalid_layout_batch_shapes_dtypes_devices_and_logits_are_rejected(
    architecture,
):
    model = _model(architecture)
    identity, codec = _codec_for(model, architecture)
    tokens = _tokens(model, length=4)
    state, _, layers = _state_from_tokens(model, identity, architecture, tokens)

    with pytest.raises(ValueError, match="one K/V pair"):
        codec.reservation_bytes(
            TransformerInferenceState(
                identity,
                architecture,
                layers[:-1],
                state.final_position_logits,
            )
        )
    with pytest.raises(ValueError, match="batch size one"):
        batched = tuple(
            (key.repeat(2, 1, 1, 1), value.repeat(2, 1, 1, 1)) for key, value in layers
        )
        codec.reservation_bytes(
            TransformerInferenceState(
                identity, architecture, batched, state.final_position_logits
            )
        )
    with pytest.raises(ValueError, match="key/value shapes differ"):
        bad = list(layers)
        key, value = bad[0]
        bad[0] = (key, value[:, :, :-1])
        codec.reservation_bytes(
            TransformerInferenceState(
                identity,
                architecture,
                tuple(bad),
                state.final_position_logits,
            )
        )
    with pytest.raises(ValueError, match="same cached sequence"):
        bad = list(layers)
        key, value = bad[1]
        bad[1] = (key[:, :, :-1], value[:, :, :-1])
        codec.reservation_bytes(
            TransformerInferenceState(
                identity,
                architecture,
                tuple(bad),
                state.final_position_logits,
            )
        )
    with pytest.raises(ValueError, match="dtype"):
        bad = ((layers[0][0].double(), layers[0][1].double()), *layers[1:])
        codec.reservation_bytes(
            TransformerInferenceState(
                identity, architecture, bad, state.final_position_logits
            )
        )
    with pytest.raises(ValueError, match="device"):
        bad = ((layers[0][0].to("meta"), layers[0][1].to("meta")), *layers[1:])
        codec.reservation_bytes(
            TransformerInferenceState(
                identity, architecture, bad, state.final_position_logits
            )
        )
    with pytest.raises(ValueError, match="final_position_logits"):
        codec.reservation_bytes(
            TransformerInferenceState(
                identity,
                architecture,
                layers,
                torch.zeros(
                    (1, 2, model.config.vocab_size),
                    dtype=model.embed_tokens.weight.dtype
                    if architecture == BITNET_ARCHITECTURE
                    else model.embedding.weight.dtype,
                ),
            )
        )

    wrong_identity = CompatibilityIdentity(
        **{**identity.__dict__, "model_revision": "other"}
    )
    with pytest.raises(ValueError, match="identity"):
        codec.reservation_bytes(
            TransformerInferenceState(
                wrong_identity,
                architecture,
                layers,
                state.final_position_logits,
            )
        )


def test_cache_invalidation_while_leased_keeps_fork_valid_until_close():
    model = _foundation()
    identity, codec = _codec_for(model, FOUNDATION_ARCHITECTURE)
    tokens = _tokens(model, length=4)
    state, _, _ = _state_from_tokens(model, identity, FOUNDATION_ARCHITECTURE, tokens)
    size = codec.reservation_bytes(state)
    cache = PrefixCache(MemoryBudget(size.cpu_bytes, size.gpu_bytes))
    assert (
        cache.insert(identity, tokens[0].tolist(), state, codec)
        is InsertResult.INSERTED
    )

    lease = cache.lookup(identity, tokens[0].tolist())
    assert lease is not None
    assert cache.invalidate_residency(identity.residency_id) == 1
    assert cache.lookup(identity, tokens[0].tolist()) is None
    assert cache.statistics().resident_bytes == size
    with torch.inference_mode():
        forked = lease.fork()
    assert forked.final_position_logits.shape == (1, 1, model.config.vocab_size)
    lease.close()
    assert cache.statistics().resident_bytes == MemoryUsage()


def test_eviction_keeps_codec_snapshot_charged_until_active_lease_closes():
    model = _foundation()
    identity, codec = _codec_for(model, FOUNDATION_ARCHITECTURE)
    first_tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    second_tokens = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    first_state, _, _ = _state_from_tokens(
        model, identity, FOUNDATION_ARCHITECTURE, first_tokens
    )
    second_state, _, _ = _state_from_tokens(
        model, identity, FOUNDATION_ARCHITECTURE, second_tokens
    )
    per_snapshot = codec.reservation_bytes(first_state)
    cache = PrefixCache(MemoryBudget(per_snapshot.cpu_bytes, per_snapshot.gpu_bytes))
    assert (
        cache.insert(identity, first_tokens[0].tolist(), first_state, codec)
        is InsertResult.INSERTED
    )

    lease = cache.lookup(identity, first_tokens[0].tolist())
    assert lease is not None
    assert (
        cache.insert(identity, second_tokens[0].tolist(), second_state, codec)
        is InsertResult.REJECTED_CAPACITY
    )
    assert cache.statistics().resident_bytes == per_snapshot
    assert lease.fork().identity == identity
    lease.close()

    assert (
        cache.insert(identity, second_tokens[0].tolist(), second_state, codec)
        is InsertResult.INSERTED
    )
    stats = cache.statistics()
    assert stats.resident_bytes == per_snapshot
    assert stats.resident_entries == 1
    assert stats.evictions == 1
    assert cache.lookup(identity, first_tokens[0].tolist()) is None
    current = cache.lookup(identity, second_tokens[0].tolist())
    assert current is not None
    current.close()


def test_codec_callback_failures_do_not_publish_or_leave_reservations():
    model = _foundation()
    identity, codec = _codec_for(model, FOUNDATION_ARCHITECTURE)

    def fail_capture(state):
        raise RuntimeError("injected snapshot callback failure")

    codec.capture = fail_capture
    tokens = _tokens(model, length=3)
    state, _, _ = _state_from_tokens(model, identity, FOUNDATION_ARCHITECTURE, tokens)
    cache = PrefixCache(MemoryBudget(8 * 1024 * 1024, 0))
    with pytest.raises(RuntimeError, match="injected snapshot callback"):
        cache.insert(identity, tokens[0].tolist(), state, codec)
    stats = cache.statistics()
    assert stats.resident_entries == 0
    assert stats.reserved_bytes == MemoryUsage()
    assert cache.lookup(identity, tokens[0].tolist()) is None


def test_local_foundation_checkpoint_codec_capture_and_fork():
    checkpoint = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "m59_synthetic"
        / "synthetic-foundation.safetensors"
    )
    model = load_foundation(checkpoint).eval()
    identity, codec = _codec_for(model, FOUNDATION_ARCHITECTURE)
    tokens = torch.tensor([[1, 3, 7, 11, 19]], dtype=torch.long)
    with torch.inference_mode():
        state, logits, layers = _state_from_tokens(
            model, identity, FOUNDATION_ARCHITECTURE, tokens
        )
        snapshot = codec.capture(state)
        forked = codec.fork(snapshot)
        torch.testing.assert_close(
            forked.final_position_logits, logits[:, -1:, :], atol=0, rtol=0
        )
        _assert_layers_exact(forked.layers, layers)
        codec.release(snapshot)


def test_final_position_logits_are_included_in_codec_accounting():
    model = _foundation()
    identity, codec = _codec_for(model, FOUNDATION_ARCHITECTURE)
    tokens = _tokens(model, length=5)
    with torch.inference_mode():
        state, _, _ = _state_from_tokens(
            model, identity, FOUNDATION_ARCHITECTURE, tokens
        )
        snapshot = codec.capture(state)
        accounted = codec.accounted_bytes(snapshot)
        kv_bytes = sum(
            _view_span_bytes(tensor) for layer in state.layers for tensor in layer
        )
        logits_bytes = _view_span_bytes(state.final_position_logits)
    assert accounted.cpu_bytes == kv_bytes + logits_bytes
    assert accounted.cpu_bytes > kv_bytes
    assert codec.metadata(snapshot).final_logits_stored
    codec.release(snapshot)
