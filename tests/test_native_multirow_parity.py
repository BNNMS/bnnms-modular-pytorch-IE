"""Qualify that native packed BitNet linear backends treat activation rows independently.

No optimization is implemented here; these tests exercise the existing native
backends. Each backend runs the same batch of activation rows together, and this
suite checks that matches running every row on its own. Independent execution is
the oracle: each single-row output must equal that row's standalone ``linear``
result, and mutating one row must not change the others' outputs.

The native kernel quantizes activations internally (int32 fixed-point via
``quantize_activations_fixed``), so the faithful "one row" reference is simply the
same ``linear`` invoked on that row alone -- batch size changes nothing per row.
This deliberately avoids the plain float reference path (``quantize_activations``),
which diverges from the native fixed-point path for arbitrary float activations by
design, which is why the parity check must be native-vs-native rather than
native-vs-float.
"""

import pytest
import torch

from bananamilkshakes.core.bitnet_backend import resolve_backend

# scalar / avx2 float backends; avx2 is skipped when it cannot be resolved.
try:
    SCALAR = resolve_backend("packed-scalar")
except RuntimeError as error:
    pytest.skip(f"Optional C++ compiler unavailable: {error}")
AVX2 = resolve_backend("packed-avx2")


def _pack(ternary):
    """Pack 4 ternary rows per uint8 byte, bit-shifted to disambiguate rows."""
    rows = (ternary.shape[0] + 3) // 4
    packed = torch.zeros((rows, ternary.shape[1]), dtype=torch.uint8)
    for row in range(ternary.shape[0]):
        packed[row % rows] |= (ternary[row] + 1).to(torch.uint8) << (2 * (row // rows))
    return packed


def _independent_rows(backend, activations, packed, out_features, weight_scale):
    """Run each activation row through its own native call and stack them."""
    return torch.cat(
        [
            backend.linear(
                activations[i : i + 1].contiguous(), packed, out_features, weight_scale
            )
            for i in range(activations.shape[0])
        ],
        dim=0,
    )


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
def test_batched_matches_independent_rows_scalar(num_rows):
    generator = torch.Generator().manual_seed(1337)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    activations = torch.randn((num_rows, 5), generator=generator, dtype=torch.bfloat16)
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    actual = SCALAR.linear(activations.contiguous(), packed, out_features, weight_scale)
    expected = _independent_rows(
        SCALAR, activations, packed, out_features, weight_scale
    )

    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
def test_avx2_batched_matches_independent_rows(num_rows):
    if AVX2 is None:
        pytest.skip("AVX2 backend unavailable")
    generator = torch.Generator().manual_seed(2024)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    activations = torch.randn((num_rows, 5), generator=generator, dtype=torch.bfloat16)
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    actual = AVX2.linear(activations.contiguous(), packed, out_features, weight_scale)
    expected = _independent_rows(AVX2, activations, packed, out_features, weight_scale)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
def test_lut_scalar_batched_matches_independent_rows(num_rows):
    try:
        lut = resolve_backend("packed-lut-scalar")
    except (RuntimeError, ValueError):
        pytest.skip("packed-lut-scalar backend unavailable")
    generator = torch.Generator().manual_seed(99)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    activations = torch.randn((num_rows, 5), generator=generator, dtype=torch.bfloat16)
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    actual = lut.linear(activations.contiguous(), packed, out_features, weight_scale)
    expected = _independent_rows(lut, activations, packed, out_features, weight_scale)

    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
def test_lut_threaded_batched_matches_independent_rows(num_rows):
    try:
        lut = resolve_backend("packed-lut-threaded")
    except (RuntimeError, ValueError):
        pytest.skip("packed-lut-threaded backend unavailable")
    generator = torch.Generator().manual_seed(100)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    activations = torch.randn((num_rows, 5), generator=generator, dtype=torch.bfloat16)
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    actual = lut.linear(activations.contiguous(), packed, out_features, weight_scale)
    expected = _independent_rows(lut, activations, packed, out_features, weight_scale)

    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_mutation_of_one_row_does_not_change_other_rows():
    generator = torch.Generator().manual_seed(555)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    base = torch.randn((4, 5), generator=generator, dtype=torch.bfloat16)
    mutated = base.clone()
    mutated[0] = torch.randn(
        1, 5, generator=torch.Generator().manual_seed(999), dtype=torch.bfloat16
    )

    base_outputs = SCALAR.linear(base.contiguous(), packed, out_features, weight_scale)
    mutated_outputs = SCALAR.linear(
        mutated.contiguous(), packed, out_features, weight_scale
    )

    for row in range(4):
        if row == 0:
            continue
        assert torch.equal(base_outputs[row], mutated_outputs[row]), (
            f"row {row} changed unexpectedly"
        )


def test_all_eight_rows_mutate_together_but_only_target_changes():
    generator = torch.Generator().manual_seed(314)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    base = torch.randn((8, 5), generator=generator, dtype=torch.bfloat16)
    target = 3
    perturbed = base.clone()
    perturbed[target] = torch.randn(
        1, 5, generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16
    )

    base_outputs = SCALAR.linear(base.contiguous(), packed, out_features, weight_scale)
    perturbed_outputs = SCALAR.linear(
        perturbed.contiguous(), packed, out_features, weight_scale
    )

    # The perturbed row's output must differ from the baseline.
    assert not torch.equal(base_outputs[target], perturbed_outputs[target])
    # All other rows must be unchanged.
    for row in range(8):
        if row == target:
            continue
        assert torch.equal(base_outputs[row], perturbed_outputs[row])


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
def test_avx2_mutation_of_one_row_does_not_change_other_rows(num_rows):
    if AVX2 is None:
        pytest.skip("AVX2 backend unavailable")
    generator = torch.Generator().manual_seed(77)
    width = 64
    ternary = torch.randint(-1, 2, (width, 5), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    out_features = 7
    activations = torch.randn((num_rows, 5), generator=generator, dtype=torch.bfloat16)
    weight_scale = torch.tensor([0.75], dtype=torch.bfloat16)

    base_outputs = AVX2.linear(
        activations.contiguous(), packed, out_features, weight_scale
    )
    mutated = activations.clone()
    mutated[0] = torch.randn(
        1, 5, generator=torch.Generator().manual_seed(123), dtype=torch.bfloat16
    )
    mutated_outputs = AVX2.linear(
        mutated.contiguous(), packed, out_features, weight_scale
    )

    for row in range(num_rows):
        if row == 0:
            continue
        assert torch.equal(base_outputs[row], mutated_outputs[row])
