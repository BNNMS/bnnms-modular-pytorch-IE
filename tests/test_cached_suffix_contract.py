"""Current cached-suffix contracts and causal-mask checks for IE-026A."""

import pytest
import torch

from bananamilkshakes.core.bitnet import BitLinear, BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import Foundation, FoundationConfig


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
        torch.manual_seed(260201)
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
        torch.manual_seed(260202)
        model = BitNetModel(config).eval()
    generator = torch.Generator().manual_seed(260203)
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


@pytest.fixture(params=[("foundation", _foundation, 1e-5), ("bitnet", _bitnet, 5e-2)])
def model_case(request):
    name, factory, tolerance = request.param
    return name, factory(), tolerance


def test_single_token_cached_decode_is_supported(model_case):
    _, model, _ = model_case
    prefix = torch.tensor([[1, 2, 3]], dtype=torch.long)
    suffix = torch.tensor([[4]], dtype=torch.long)

    with torch.inference_mode():
        _, cache = model.forward_with_kv(prefix)
        logits, grown_cache = model.forward_with_kv(suffix, cache)

    assert logits.shape == (1, 1, model.config.vocab_size)
    assert all(
        layer[0].size(2) == prefix.size(1) + suffix.size(1) for layer in grown_cache
    )


def test_multi_token_cached_decode_matches_full_prefill(model_case):
    _, model, tolerance = model_case
    prefix = torch.tensor([[1, 2, 3]], dtype=torch.long)
    suffix = torch.tensor([[4, 5]], dtype=torch.long)

    with torch.inference_mode():
        expected_logits, expected_cache = model.forward_with_kv(
            torch.cat((prefix, suffix), dim=1)
        )
        _, prefix_cache = model.forward_with_kv(prefix)
        actual_logits, actual_cache = model.forward_with_kv(suffix, prefix_cache)

    torch.testing.assert_close(
        actual_logits,
        expected_logits[:, prefix.size(1) :],
        atol=tolerance,
        rtol=tolerance,
    )
    for actual_layer, expected_layer in zip(actual_cache, expected_cache, strict=True):
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def test_sequential_cached_decode_matches_full_prefill(model_case):
    _, model, tolerance = model_case
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)

    with torch.inference_mode():
        full_logits, _ = model.forward_with_kv(tokens)
        cached_logits, cache = model.forward_with_kv(tokens[:, :3])
        pieces = [cached_logits]
        for index in range(3, tokens.size(1)):
            step_logits, cache = model.forward_with_kv(
                tokens[:, index : index + 1], cache
            )
            pieces.append(step_logits)
        sequential_logits = torch.cat(pieces, dim=1)

    torch.testing.assert_close(
        sequential_logits, full_logits, atol=tolerance, rtol=tolerance
    )
    assert all(layer[0].size(2) == tokens.size(1) for layer in cache)


def test_expected_rectangular_causal_visibility_for_cached_suffix():
    prefix_length = 3
    suffix_length = 3
    key_positions = torch.arange(prefix_length + suffix_length)
    query_end_positions = prefix_length + torch.arange(suffix_length)
    visible = key_positions.unsqueeze(0) <= query_end_positions.unsqueeze(1)
    expected = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, True, False],
            [True, True, True, True, True, True],
        ]
    )
    assert torch.equal(visible, expected)
