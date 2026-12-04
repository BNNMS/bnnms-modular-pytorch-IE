"""Deterministic cached multi-token suffix parity and validation tests."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from bananamilkshakes.core.bitnet import BitLinear, BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import (
    ATTENTION_ADAPTER_PROJECTIONS,
    Foundation,
    FoundationConfig,
    TokenValidationError,
    attachment_sites,
)

TOLERANCES = {"foundation": 1e-5, "bitnet": 5e-2}
SUFFIX_CASES = [
    (1, 1, 1),
    (1, 2, 2),
    (1, 4, 4),
    (3, 1, 2),
    (3, 2, 4),
    (3, 4, 1),
    (5, 1, 4),
    (5, 2, 1),
    (5, 4, 2),
]


@pytest.fixture(scope="module", autouse=True)
def _single_threaded_cpu():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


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
        torch.manual_seed(260301)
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
        torch.manual_seed(260302)
        model = BitNetModel(config).eval()
    generator = torch.Generator().manual_seed(260303)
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


def _make_model(name):
    return _foundation() if name == "foundation" else _bitnet()


def _tokens(model, batch, length, seed):
    vocab_size = model.config.vocab_size
    rows = torch.arange(batch, dtype=torch.long)[:, None]
    positions = torch.arange(length, dtype=torch.long)[None, :]
    tokens = (seed + rows * 7 + positions * 3) % vocab_size
    assert torch.unique(tokens, dim=0).size(0) == batch
    return tokens


def _assert_cache_close(actual_cache, expected_cache, *, atol, rtol):
    assert len(actual_cache) == len(expected_cache)
    max_error = 0.0
    for actual_layer, expected_layer in zip(actual_cache, expected_cache, strict=True):
        assert len(actual_layer) == len(expected_layer) == 2
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            max_error = max(max_error, (actual - expected).abs().max().item())
    return max_error


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
@pytest.mark.parametrize("prefix_length,suffix_length,batch_size", SUFFIX_CASES)
def test_cached_suffix_matches_full_prefill_logits_and_every_kv(
    model_name, prefix_length, suffix_length, batch_size
):
    model = _make_model(model_name)
    tolerance = TOLERANCES[model_name]
    tokens = _tokens(
        model,
        batch_size,
        prefix_length + suffix_length,
        seed=prefix_length + suffix_length,
    )
    prefix, suffix = tokens[:, :prefix_length], tokens[:, prefix_length:]

    with torch.inference_mode():
        full_logits, full_cache = model.forward_with_kv(tokens)
        _, prefix_cache = model.forward_with_kv(prefix)
        suffix_logits, suffix_cache = model.forward_with_kv(suffix, prefix_cache)

    torch.testing.assert_close(
        suffix_logits,
        full_logits[:, prefix_length:],
        atol=tolerance,
        rtol=tolerance,
    )
    _assert_cache_close(suffix_cache, full_cache, atol=tolerance, rtol=tolerance)
    expected_kv_heads = (
        model.config.heads
        if model_name == "foundation"
        else model.config.num_key_value_heads
    )
    for key, value in suffix_cache:
        assert key.shape == value.shape
        assert key.shape[:2] == (batch_size, expected_kv_heads)
        assert key.size(2) == prefix_length + suffix_length


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
def test_sequential_and_multi_token_suffixes_and_consecutive_calls_match(
    model_name,
):
    model = _make_model(model_name)
    tolerance = TOLERANCES[model_name]
    tokens = _tokens(model, batch=2, length=11, seed=8)
    prefix = tokens[:, :3]
    first_suffix = tokens[:, 3:7]
    second_suffix = tokens[:, 7:]

    with torch.inference_mode():
        _, prefix_cache = model.forward_with_kv(prefix)
        multi_logits, multi_cache = model.forward_with_kv(first_suffix, prefix_cache)

        sequential_cache = prefix_cache
        sequential_logits = []
        for index in range(first_suffix.size(1)):
            logits, sequential_cache = model.forward_with_kv(
                first_suffix[:, index : index + 1], sequential_cache
            )
            sequential_logits.append(logits)
        sequential_logits = torch.cat(sequential_logits, dim=1)

        second_logits, consecutive_cache = model.forward_with_kv(
            second_suffix, multi_cache
        )
        one_shot_logits, one_shot_cache = model.forward_with_kv(
            tokens[:, 3:], prefix_cache
        )

    torch.testing.assert_close(
        multi_logits, sequential_logits, atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        second_logits,
        one_shot_logits[:, first_suffix.size(1) :],
        atol=tolerance,
        rtol=tolerance,
    )
    _assert_cache_close(
        consecutive_cache, one_shot_cache, atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
def test_last_position_logits_match_full_suffix_result_and_cache(model_name):
    model = _make_model(model_name)
    tolerance = TOLERANCES[model_name]
    tokens = _tokens(model, batch=2, length=8, seed=4)
    prefix, suffix = tokens[:, :3], tokens[:, 3:]

    with torch.inference_mode():
        full_logits, full_cache = model.forward_with_kv(tokens)
        _, prefix_cache = model.forward_with_kv(prefix)
        all_logits, all_cache = model.forward_with_kv(suffix, prefix_cache)
        last_logits, last_cache = model.forward_with_kv_last(suffix, prefix_cache)

    torch.testing.assert_close(
        last_logits, all_logits[:, -1:], atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        last_logits, full_logits[:, -1:], atol=tolerance, rtol=tolerance
    )
    _assert_cache_close(last_cache, all_cache, atol=0, rtol=0)
    _assert_cache_close(last_cache, full_cache, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
def test_later_suffix_token_cannot_change_earlier_suffix_logits(model_name):
    model = _make_model(model_name)
    tolerance = TOLERANCES[model_name]
    prefix = _tokens(model, batch=1, length=3, seed=2)
    suffix_a = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    suffix_b = suffix_a.clone()
    suffix_b[:, -1] = (suffix_b[:, -1] + 1) % model.config.vocab_size

    with torch.inference_mode():
        _, cache_a = model.forward_with_kv(prefix)
        logits_a, _ = model.forward_with_kv(suffix_a, cache_a)
        _, cache_b = model.forward_with_kv(prefix)
        logits_b, _ = model.forward_with_kv(suffix_b, cache_b)

    torch.testing.assert_close(
        logits_a[:, :-1], logits_b[:, :-1], atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
def test_batched_suffix_results_equal_independent_members(model_name):
    model = _make_model(model_name)
    tolerance = TOLERANCES[model_name]
    prompts = _tokens(model, batch=4, length=7, seed=5)
    suffix = _tokens(model, batch=4, length=3, seed=9)

    with torch.inference_mode():
        _, prefix_cache = model.forward_with_kv(prompts)
        batched_logits, batched_cache = model.forward_with_kv(suffix, prefix_cache)
        independent_logits = []
        independent_caches = []
        for row in range(4):
            _, row_cache = model.forward_with_kv(prompts[row : row + 1])
            logits, row_cache = model.forward_with_kv(suffix[row : row + 1], row_cache)
            independent_logits.append(logits)
            independent_caches.append(row_cache)

    for row in range(4):
        torch.testing.assert_close(
            batched_logits[row : row + 1],
            independent_logits[row],
            atol=tolerance,
            rtol=tolerance,
        )
        for layer_index, layer in enumerate(batched_cache):
            for value_index in range(2):
                torch.testing.assert_close(
                    layer[value_index][row : row + 1],
                    independent_caches[row][layer_index][value_index],
                    atol=tolerance,
                    rtol=tolerance,
                )


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
def test_context_boundary_and_overflow(model_name):
    model = _make_model(model_name)
    max_length = model.config.max_seq_len
    tokens = _tokens(model, batch=1, length=max_length, seed=1)

    with torch.inference_mode():
        _, prefix_cache = model.forward_with_kv(tokens[:, :-4])
        logits, grown_cache = model.forward_with_kv(tokens[:, -4:], prefix_cache)
    assert logits.size(1) == 4
    assert all(layer[0].size(2) == max_length for layer in grown_cache)

    with torch.inference_mode():
        _, full_cache = model.forward_with_kv(tokens)
        with pytest.raises(TokenValidationError, match="nonempty"):
            model.forward_with_kv(torch.tensor([[1]], dtype=torch.long), full_cache)


@pytest.mark.parametrize("model_name", ["foundation", "bitnet"])
def test_invalid_cache_shapes_and_batch_are_rejected(model_name):
    model = _make_model(model_name)
    prefix = _tokens(model, batch=2, length=4, seed=3)
    suffix = _tokens(model, batch=2, length=2, seed=6)

    with torch.inference_mode():
        _, cache = model.forward_with_kv(prefix)

    with pytest.raises(TokenValidationError, match="batch"):
        model.forward_with_kv(suffix[:1], cache)

    bad_batch = list(cache)
    key, value = cache[0]
    bad_batch[0] = (key[:1], value[:1])
    with pytest.raises(TokenValidationError, match="Inconsistent|batch"):
        model.forward_with_kv(suffix, tuple(bad_batch))

    bad_length = list(cache)
    key, value = cache[1]
    bad_length[1] = (key[:, :, :-1], value[:, :, :-1])
    with pytest.raises(TokenValidationError, match="Inconsistent"):
        model.forward_with_kv(suffix, tuple(bad_length))

    bad_pair = list(cache)
    key, value = cache[0]
    bad_pair[0] = (key, value[:, :, :-1])
    with pytest.raises(TokenValidationError, match="shape"):
        model.forward_with_kv(suffix, tuple(bad_pair))

    bad_dtype = list(cache)
    key, value = cache[0]
    bad_dtype[0] = (key.to(torch.float64), value.to(torch.float64))
    with pytest.raises(TokenValidationError, match="metadata"):
        model.forward_with_kv(suffix, tuple(bad_dtype))

    bad_device = list(cache)
    key, value = cache[0]
    bad_device[0] = (key.to("meta"), value.to("meta"))
    with pytest.raises(TokenValidationError, match="metadata"):
        model.forward_with_kv(suffix, tuple(bad_device))

    with pytest.raises(TokenValidationError, match="int64"):
        model.forward_with_kv(suffix.to(torch.int32), cache)
    with pytest.raises(TokenValidationError, match="nonempty"):
        model.forward_with_kv(torch.empty((0, 1), dtype=torch.long), cache)
    with pytest.raises(TokenValidationError, match="nonempty"):
        model.forward_with_kv(torch.empty((2, 0), dtype=torch.long), cache)
    with pytest.raises(TokenValidationError, match="nonempty"):
        model.forward_with_kv(torch.ones((2, 1, 1), dtype=torch.long), cache)
    with pytest.raises(TokenValidationError, match="Token IDs"):
        model.forward_with_kv(torch.full_like(suffix, model.config.vocab_size), cache)


def test_incoming_cache_is_not_mutated_by_suffix_calls():
    for model_name in ("foundation", "bitnet"):
        model = _make_model(model_name)
        tolerance = TOLERANCES[model_name]
        prefix = _tokens(model, batch=2, length=3, seed=2)
        suffix = _tokens(model, batch=2, length=4, seed=7)
        with torch.inference_mode():
            _, cache = model.forward_with_kv(prefix)
            frozen = tuple(tuple(tensor.clone() for tensor in layer) for layer in cache)
            _, _ = model.forward_with_kv(suffix, cache)
        _assert_cache_close(cache, frozen, atol=0, rtol=0)
        assert tolerance > 0


def test_foundation_adapter_outputs_match_full_and_cached_suffix():
    model = _foundation()
    tokens = _tokens(model, batch=2, length=9, seed=11)
    prefix, suffix = tokens[:, :3], tokens[:, 3:]
    generator = torch.Generator().manual_seed(260304)
    adapters = {}
    for site in attachment_sites(model.config):
        width = model.config.width
        branch = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            branch.weight.normal_(generator=generator, std=0.03)
        adapters[site] = branch
    tolerance = TOLERANCES["foundation"]

    with torch.inference_mode():
        full_logits, full_cache = model.forward_with_kv(tokens, adapters=adapters)
        _, prefix_cache = model.forward_with_kv(prefix, adapters=adapters)
        suffix_logits, suffix_cache = model.forward_with_kv(
            suffix, prefix_cache, adapters=adapters
        )

    torch.testing.assert_close(
        suffix_logits, full_logits[:, prefix.size(1) :], atol=tolerance, rtol=tolerance
    )
    _assert_cache_close(suffix_cache, full_cache, atol=tolerance, rtol=tolerance)
    assert len(adapters) == model.config.layers * len(ATTENTION_ADAPTER_PROJECTIONS)


def test_bitnet_grouped_query_cache_stays_compact_after_suffix():
    model = _bitnet()
    tokens = _tokens(model, batch=2, length=8, seed=7)
    with torch.inference_mode():
        _, prefix_cache = model.forward_with_kv(tokens[:, :3])
        _, suffix_cache = model.forward_with_kv(tokens[:, 3:], prefix_cache)
    assert model.config.num_attention_heads > model.config.num_key_value_heads
    assert all(
        key.size(1) == value.size(1) == model.config.num_key_value_heads
        for key, value in suffix_cache
    )
