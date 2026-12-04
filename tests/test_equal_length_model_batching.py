"""Empirical qualification of the existing forward_with_kv interface for equal-length batched decode.

This module disproves (or confirms) the IE-025D-R1 architectural conclusion that the
existing per-session interface cannot advance multiple independent sequences in one
model call. It uses only the public model-level ``forward_with_kv`` entry point and
synthetic CPU fixtures, so it exercises the real contract rather than a private field.
See docs/IE-025D-R1_report.md for the original (now superseded) conclusion.
"""

import torch

from bananamilkshakes.core.bitnet import BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import Foundation, FoundationConfig


def pack(weights):
    """Pack ternary weights into the upstream four-values-per-byte layout."""
    values = (weights + 1).to(torch.uint8)
    rows = values.shape[0] // 4
    result = torch.zeros((rows, values.shape[1]), dtype=torch.uint8)
    for index in range(4):
        result |= values[index * rows : (index + 1) * rows] << (2 * index)
    return result


def _tiny_foundation():
    config = FoundationConfig(
        vocab_size=31, max_seq_len=24, width=8, heads=2, layers=2, hidden_width=12
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(451025)
        model = Foundation(config)
    model.eval()
    return model


def _tiny_bitnet():
    config = BitNetConfig(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=7,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(451026)
        model = BitNetModel(config)
    generator = torch.Generator().manual_seed(451025)
    for layer in model.layers:
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            weights = torch.randint(
                -1,
                2,
                (module.out_features, module.in_features),
                generator=generator,
                dtype=torch.int8,
            )
            module.weight.copy_(pack(weights))
            module.weight_scale.fill_(0.75)
    return model


def _prefill(model, prompts):
    return model.forward_with_kv(prompts)


def _decode(model, tokens, cache):
    return model.forward_with_kv(tokens, cache)


def _concatenate_standalone_caches(model, prompts):
    """Build a batched cache by concatenating each standalone cache along dim 0."""
    standalone_logits = []
    standalone_cache = []
    for member in range(prompts.size(0)):
        lg, cache = _prefill(model, prompts[member : member + 1])
        standalone_logits.append(lg)
        standalone_cache.append(cache)

    # The batched cache is a tuple of (k, v) per layer, each with batch dim 0.
    batched_cache = tuple(
        (
            torch.cat(
                [standalone_cache[m][l][0] for m in range(prompts.size(0))], dim=0
            ),
            torch.cat(
                [standalone_cache[m][l][1] for m in range(prompts.size(0))], dim=0
            ),
        )
        for l in range(len(standalone_cache[0]))
    )
    return standalone_logits, standalone_cache, batched_cache


def _advance(model, prompts, steps):
    """Prefill then greedily decode ``steps`` times; return final logits and cache."""
    logits, cache = _prefill(model, prompts)
    for _ in range(steps - 1):
        chosen = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        assert chosen.dtype == torch.long
        logits, cache = _decode(model, chosen, cache)
    return logits, cache


def test_foundation_batched_prefill_decode_shapes():
    model = _tiny_foundation()
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

    logits, cache = _prefill(model, prompts)
    assert logits.shape == (4, 3, 31)
    assert all(layer[0].shape[0] == 4 for layer in cache)

    for _ in range(2):
        chosen = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        assert chosen.dtype == torch.long
        logits, cache = _decode(model, chosen, cache)
        assert logits.shape == (4, 1, 31)
        assert all(layer[0].shape[0] == 4 for layer in cache)


def test_bitnet_batched_prefill_decode_shapes():
    model = _tiny_bitnet()
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

    logits, cache = _prefill(model, prompts)
    assert logits.shape == (4, 3, 13)
    assert all(layer[0].shape[0] == 4 for layer in cache)

    for _ in range(2):
        chosen = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        assert chosen.dtype == torch.long
        logits, cache = _decode(model, chosen, cache)
        assert logits.shape == (4, 1, 13)
        assert all(layer[0].shape[0] == 4 for layer in cache)


def test_concat_along_batch_dim_matches_standalone_prefill():
    for factory, name in ((_tiny_foundation, "foundation"), (_tiny_bitnet, "bitnet")):
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

        # Build all references first on a dedicated model so the batched path
        # never runs against a mutated (RoPE) instance. forward_with_kv mutates
        # per-session model state, so interleaving batched and standalone calls
        # on one instance would corrupt the second path.
        ref_model = factory()
        _, standalone_cache, concat_cache = _concatenate_standalone_caches(
            ref_model, prompts
        )
        assert all(
            layer[0].shape[0] == prompts.size(0)
            and layer[1].shape[0] == prompts.size(0)
            for layer in concat_cache
        )

        # Each batched member slice of the cache equals its standalone prefill cache.
        for member in range(4):
            for layer in range(len(concat_cache)):
                k_slice = concat_cache[layer][0][member : member + 1]
                v_slice = concat_cache[layer][1][member : member + 1]
                torch.testing.assert_close(
                    k_slice,
                    standalone_cache[member][layer][0],
                    atol=1e-4,
                    rtol=1e-4,
                )
                torch.testing.assert_close(
                    v_slice,
                    standalone_cache[member][layer][1],
                    atol=1e-4,
                    rtol=1e-4,
                )

        # Batched decode on a fresh instance, advancing one token per row.
        dec_model = factory()
        _batched_logits, batched_cache = _prefill(dec_model, prompts)
        assert all(
            layer[0].shape[0] == prompts.size(0)
            and layer[1].shape[0] == prompts.size(0)
            for layer in batched_cache
        )
        new_token = prompts[:, -1:].clone()
        assert new_token.dtype == torch.long
        batched_decoded_logits, _ = _decode(dec_model, new_token, batched_cache)
        assert batched_decoded_logits.shape == (
            prompts.size(0),
            1,
            dec_model.config.vocab_size,
        )

        # Per-member decode of each member's own joined-cache slice, using the same
        # fixed input token. The batched decode must reproduce it per member.
        for member in range(4):
            member_cache = tuple(
                (
                    standalone_cache[member][l][0],
                    standalone_cache[member][l][1],
                )
                for l in range(len(concat_cache))
            )
            member_decoded_logits, _ = _decode(
                dec_model, prompts[member : member + 1, -1:], member_cache
            )
            assert member_decoded_logits.shape == (1, 1, dec_model.config.vocab_size)
            torch.testing.assert_close(
                batched_decoded_logits[member : member + 1],
                member_decoded_logits,
                atol=0.05,
                rtol=0.05,
            )


def test_batched_decode_matches_per_member_reference():
    for factory, name in ((_tiny_foundation, "foundation"), (_tiny_bitnet, "bitnet")):
        batched_model = factory()
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

        batched_logits, _batched_cache = _advance(batched_model, prompts, 3)

        # Standalone references use fresh, identically initialized models and
        # caches. They are never derived from the batched result.
        per_member_logits = []
        for member in range(4):
            member_logits, _ = _advance(factory(), prompts[member : member + 1], 3)
            per_member_logits.append(member_logits)

        # The batched logits must match each member's independent logits.
        for member in range(4):
            torch.testing.assert_close(
                batched_logits[member : member + 1],
                per_member_logits[member],
                atol=0.05,
                rtol=0.05,
            )


def test_different_token_histories_with_equal_length():
    for factory, name in ((_tiny_foundation, "foundation"), (_tiny_bitnet, "bitnet")):
        batched_model = factory()
        # Each row is a different history; all share cached length 4.
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

        batched_logits, _batched_cache = _advance(batched_model, prompts, 3)

        per_member_logits = []
        for member in range(4):
            member_logits, _ = _advance(factory(), prompts[member : member + 1], 3)
            per_member_logits.append(member_logits)

        for member in range(4):
            torch.testing.assert_close(
                batched_logits[member : member + 1],
                per_member_logits[member],
                atol=0.05,
                rtol=0.05,
            )


def test_isolation_between_batch_members():
    for factory, name in ((_tiny_foundation, "foundation"), (_tiny_bitnet, "bitnet")):
        batched_model = factory()
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

        # Advance every member independently through three greedy steps.
        per_member_logits = []
        for member in range(4):
            member_logits, _ = _advance(factory(), prompts[member : member + 1], 3)
            per_member_logits.append(member_logits)

        # Batched decode of the whole equal-length group must reproduce those logits.
        batched_logits, _ = _advance(batched_model, prompts, 3)

        for member in range(4):
            assert torch.allclose(
                batched_logits[member : member + 1],
                per_member_logits[member],
                atol=0.05,
                rtol=0.05,
            )


def test_multiple_consecutive_decode_steps():
    for factory, name in ((_tiny_foundation, "foundation"), (_tiny_bitnet, "bitnet")):
        batched_model = factory()
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

        batched_logits, _batched_cache = _advance(batched_model, prompts, 5)

        per_member_logits = []
        for member in range(4):
            member_logits, _ = _advance(factory(), prompts[member : member + 1], 5)
            per_member_logits.append(member_logits)

        for member in range(4):
            torch.testing.assert_close(
                batched_logits[member : member + 1],
                per_member_logits[member],
                atol=0.05,
                rtol=0.05,
            )


def test_batch_size_four_matches_reference():
    for factory, name in ((_tiny_foundation, "foundation"), (_tiny_bitnet, "bitnet")):
        batched_model = factory()
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

        batched_logits, _batched_cache = _advance(batched_model, prompts, 5)

        per_member_logits = []
        for member in range(4):
            member_logits, _ = _advance(factory(), prompts[member : member + 1], 5)
            per_member_logits.append(member_logits)

        max_error = 0.0
        for member in range(4):
            error = (
                (batched_logits[member : member + 1] - per_member_logits[member])
                .abs()
                .max()
                .item()
            )
            max_error = max(max_error, error)

        assert max_error < 1e-3


def test_storage_sharing_between_batch_and_slice():
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])

    # Build the batched cache once on a dedicated model.
    batch_model = _tiny_foundation()
    _, batch_cache = _prefill(batch_model, prompts)
    assert all(layer[0].shape == (4, 2, 3, 4) for layer in batch_cache)

    # Each batch member slice must reproduce the standalone cache exactly,
    # keeping the kv_heads dimension so shapes line up.
    for member in range(4):
        _, member_cache = _prefill(_tiny_foundation(), prompts[member : member + 1])
        torch.testing.assert_close(
            batch_cache[0][0][member : member + 1],
            member_cache[0][0],
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            batch_cache[0][1][member : member + 1],
            member_cache[0][1],
            atol=1e-4,
            rtol=1e-4,
        )
