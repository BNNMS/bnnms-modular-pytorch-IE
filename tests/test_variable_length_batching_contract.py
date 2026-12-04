"""Mathematical contract oracles for future variable-length KV batching.

These tests do not invoke production model or scheduler APIs. They qualify the
positions, mask and cache-extraction rules proposed by IE-025E-R1 only.
"""

from __future__ import annotations

import math

import pytest
import torch


def _validate_lengths(lengths, suffix_length, max_context):
    if not lengths or any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("prefix lengths must be positive integers")
    if type(suffix_length) is not int or suffix_length < 1:
        raise ValueError("suffix length must be a positive integer")
    if type(max_context) is not int or max_context < 1:
        raise ValueError("max_context must be a positive integer")
    if any(length + suffix_length > max_context for length in lengths):
        raise ValueError("member exceeds the logical context limit")


def _logical_suffix_positions(lengths, suffix_length, max_context):
    _validate_lengths(lengths, suffix_length, max_context)
    return torch.tensor(
        [
            [prefix_length + index for index in range(suffix_length)]
            for prefix_length in lengths
        ],
        dtype=torch.long,
    )


def _padded_suffix_visibility(lengths, suffix_length):
    """Return [batch, 1, suffix, padded-prefix-plus-suffix] visibility."""
    if not lengths or any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("prefix lengths must be positive integers")
    padded_prefix = max(lengths)
    batch_size = len(lengths)
    prefix_key_positions = torch.arange(padded_prefix)
    prefix_visible = (
        prefix_key_positions[None, None, :] < torch.tensor(lengths)[:, None, None]
    )
    prefix_visible = prefix_visible.expand(batch_size, suffix_length, padded_prefix)

    query_suffix_positions = torch.arange(suffix_length)[:, None]
    key_suffix_positions = torch.arange(suffix_length)[None, :]
    suffix_visible = (key_suffix_positions <= query_suffix_positions)[None, :, :]
    suffix_visible = suffix_visible.expand(batch_size, suffix_length, suffix_length)
    return torch.cat((prefix_visible, suffix_visible), dim=-1)[:, None, :, :]


def _extract_unpadded_rows(padded_cache, prefix_lengths, suffix_length):
    """Recover private per-row state from [B,H,max_prefix+S,D] cache output."""
    padded_prefix = max(prefix_lengths)
    assert padded_cache.shape[0] == len(prefix_lengths)
    assert padded_cache.shape[2] == padded_prefix + suffix_length
    return tuple(
        torch.cat(
            (
                padded_cache[row : row + 1, :, :prefix_length, :],
                padded_cache[
                    row : row + 1,
                    :,
                    padded_prefix : padded_prefix + suffix_length,
                    :,
                ],
            ),
            dim=2,
        ).clone()
        for row, prefix_length in enumerate(prefix_lengths)
    )


def _padding_amplification(prefix_lengths):
    if not prefix_lengths or any(length < 1 for length in prefix_lengths):
        raise ValueError("prefix lengths must be positive")
    return len(prefix_lengths) * max(prefix_lengths) / sum(prefix_lengths)


def _visible_suffix_score_pairs(prefix_lengths, suffix_length):
    return sum(
        suffix_length * prefix_length + suffix_length * (suffix_length + 1) // 2
        for prefix_length in prefix_lengths
    )


def _dense_suffix_score_pairs(prefix_lengths, suffix_length):
    return len(prefix_lengths) * suffix_length * (max(prefix_lengths) + suffix_length)


def _kv_bytes_per_token(*, layers, kv_heads, head_dim, dtype_bytes):
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def test_each_member_gets_its_own_rope_offset_and_suffix_positions():
    lengths = [2, 5, 7]
    positions = _logical_suffix_positions(lengths, suffix_length=3, max_context=10)
    assert positions.tolist() == [[2, 3, 4], [5, 6, 7], [7, 8, 9]]
    assert positions.shape == (3, 3)


def test_padded_visibility_excludes_holes_and_uses_bottom_right_suffix_causality():
    mask = _padded_suffix_visibility([2, 4], suffix_length=2)[:, 0]
    expected = torch.tensor(
        [
            [
                [True, True, False, False, True, False],
                [True, True, False, False, True, True],
            ],
            [
                [True, True, True, True, True, False],
                [True, True, True, True, True, True],
            ],
        ]
    )
    assert torch.equal(mask, expected)


def test_single_token_decode_still_masks_right_padding():
    mask = _padded_suffix_visibility([1, 3], suffix_length=1)[:, 0, 0]
    assert mask.tolist() == [[True, False, False, True], [True, True, True, True]]


def test_attention_output_is_independent_of_padded_key_values_and_scores():
    lengths = [2, 4]
    suffix_length = 2
    mask = _padded_suffix_visibility(lengths, suffix_length)
    batch, _, suffix, key_count = mask.shape
    scores = torch.zeros((batch, 1, suffix, key_count))
    values = torch.arange(batch * key_count, dtype=torch.float32).reshape(
        batch, 1, key_count, 1
    )

    def masked_attention(scores_tensor, values_tensor):
        probabilities = torch.softmax(
            scores_tensor.masked_fill(~mask, float("-inf")), dim=-1
        )
        return probabilities @ values_tensor

    expected = masked_attention(scores, values)
    changed_scores = scores.clone()
    changed_values = values.clone()
    # Row zero has pad slots [2,4), between its valid prefix and the suffix.
    changed_scores[0, :, :, 2:4] = 1e6
    changed_values[0, :, 2:4, :] = -1e6
    actual = masked_attention(changed_scores, changed_values)
    torch.testing.assert_close(actual, expected)
    assert not mask[0, :, :, 2:4].any()


def test_ragged_mask_broadcasts_over_gqa_query_heads_without_kv_expansion():
    lengths = [1, 3, 4]
    suffix_length = 2
    query_heads, kv_heads = 12, 3
    assert query_heads % kv_heads == 0
    mask = _padded_suffix_visibility(lengths, suffix_length)
    compact_kv = torch.empty((len(lengths), kv_heads, 6, 4))
    broadcast = torch.broadcast_to(
        mask, (len(lengths), query_heads, suffix_length, mask.size(-1))
    )
    assert compact_kv.shape[1] == kv_heads
    assert broadcast.shape == (3, 12, 2, 6)
    for head in range(query_heads):
        assert torch.equal(broadcast[:, head], mask[:, 0])
    # The visibility descriptor is independent of compact KV head count.
    assert mask.size(1) == 1


def test_padded_cache_rows_are_unpadded_without_advancing_logical_lengths():
    lengths = [2, 4]
    suffix_length = 2
    padded_prefix = max(lengths)
    cache = torch.full((2, 3, padded_prefix + suffix_length, 1), -999.0)
    cache[0, :, :2, :] = torch.tensor([1.0, 2.0]).view(1, 2, 1)
    cache[1, :, :4, :] = torch.tensor([10.0, 11.0, 12.0, 13.0]).view(1, 4, 1)
    cache[0, :, padded_prefix:, :] = torch.tensor([90.0, 91.0]).view(1, 2, 1)
    cache[1, :, padded_prefix:, :] = torch.tensor([190.0, 191.0]).view(1, 2, 1)

    rows = _extract_unpadded_rows(cache, lengths, suffix_length)
    assert [row.shape[2] for row in rows] == [4, 6]
    assert rows[0][0, 0, :, 0].tolist() == [1.0, 2.0, 90.0, 91.0]
    assert rows[1][0, 0, :, 0].tolist() == [10.0, 11.0, 12.0, 13.0, 190.0, 191.0]

    cache.fill_(0)
    assert rows[0][0, 0, :, 0].tolist() == [1.0, 2.0, 90.0, 91.0]
    assert rows[1][0, 0, :, 0].tolist() == [10.0, 11.0, 12.0, 13.0, 190.0, 191.0]
    assert [row.shape[2] for row in rows] == [
        length + suffix_length for length in lengths
    ]


def test_membership_changes_repad_only_the_selected_unpadded_rows():
    original = (
        torch.tensor([[[1.0], [2.0]]]),
        torch.tensor([[[10.0], [11.0], [12.0]]]),
        torch.tensor([[[20.0], [21.0], [22.0], [23.0]]]),
    )

    def pad(members):
        max_length = max(row.shape[1] for row in members)
        result = torch.full((len(members), 1, max_length, 1), -1.0)
        for index, row in enumerate(members):
            result[index, :, : row.shape[1], :] = row
        return result

    first_batch = pad((original[0], original[2]))
    assert first_batch[0, 0, :, 0].tolist() == [1.0, 2.0, -1.0, -1.0]
    assert first_batch[1, 0, :, 0].tolist() == [20.0, 21.0, 22.0, 23.0]
    second_batch = pad((original[1], original[0]))
    assert second_batch[0, 0, :, 0].tolist() == [10.0, 11.0, 12.0]
    assert second_batch[1, 0, :, 0].tolist() == [1.0, 2.0, -1.0]


def test_logical_context_limit_is_checked_per_member():
    _validate_lengths([5, 8], suffix_length=2, max_context=10)
    with pytest.raises(ValueError, match="logical context limit"):
        _validate_lengths([5, 9], suffix_length=2, max_context=10)
    with pytest.raises(ValueError, match="positive integers"):
        _validate_lengths([0, 4], suffix_length=1, max_context=10)
    with pytest.raises(ValueError, match="positive integer"):
        _logical_suffix_positions([2], suffix_length=0, max_context=10)


@pytest.mark.parametrize(
    ("lengths", "expected_ratio"),
    [
        ([768, 768, 768, 768], 1.0),
        ([512, 768, 1024, 1280], 10 / 7),
        ([128, 128, 128, 2048], 32 / 9.5),
        ([4096, 8192, 16384, 32768], 32 / 15),
    ],
    ids=("equal", "moderate-divergence", "one-long", "four-agents"),
)
def test_representative_cache_padding_amplification(lengths, expected_ratio):
    assert _padding_amplification(lengths) == pytest.approx(expected_ratio)


def test_representative_kv_bytes_and_dense_suffix_score_work_estimates():
    bytes_per_token = _kv_bytes_per_token(
        layers=32, kv_heads=8, head_dim=128, dtype_bytes=2
    )
    assert bytes_per_token == 128 * 1024

    agent_lengths = [4096, 8192, 16384, 32768]
    padded_prefix_bytes = len(agent_lengths) * max(agent_lengths) * bytes_per_token
    useful_prefix_bytes = sum(agent_lengths) * bytes_per_token
    assert padded_prefix_bytes == 16 * 1024**3
    assert useful_prefix_bytes == int(7.5 * 1024**3)
    assert padded_prefix_bytes / useful_prefix_bytes == pytest.approx(32 / 15)

    lengths = [128, 128, 128, 2048]
    dense_pairs = _dense_suffix_score_pairs(lengths, suffix_length=1)
    visible_pairs = _visible_suffix_score_pairs(lengths, suffix_length=1)
    assert dense_pairs == 4 * (2048 + 1)
    assert visible_pairs == sum(lengths) + len(lengths)
    assert dense_pairs / visible_pairs == pytest.approx(683 / 203)
    assert dense_pairs / visible_pairs < _padding_amplification(lengths)


def test_suffix_attention_work_estimate_counts_prefix_and_triangle():
    lengths = [2, 4]
    suffix_length = 2
    assert _visible_suffix_score_pairs(lengths, suffix_length) == (
        2 * 2 + 3 + 2 * 4 + 3
    )
    assert _dense_suffix_score_pairs(lengths, suffix_length) == 2 * 2 * (4 + 2)


def test_invalid_padding_amplification_inputs_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        _padding_amplification([])
    with pytest.raises(ValueError, match="positive"):
        _padding_amplification([3, 0])


# Guard that the report's score-estimate helper retains an ordinary mathematical
# result and does not silently divide by zero for valid positive contexts.
def test_score_amplification_is_finite_for_short_and_long_mixture():
    ratio = _dense_suffix_score_pairs(
        [1, 64, 1024, 8192], 1
    ) / _visible_suffix_score_pairs([1, 64, 1024, 8192], 1)
    assert math.isfinite(ratio)
    assert ratio > 1.0
