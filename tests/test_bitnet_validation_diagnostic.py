import ctypes
import shutil

import pytest
import torch
from benchmark_bitnet_validation import _build, _call, _configure


def test_prevalidated_diagnostic_matches_validated_path_and_production_rejects_mutation(
    tmp_path,
):
    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable for diagnostic-only native test")

    library_path = tmp_path / "libbitnet_prevalidated_test.so"
    _build(library_path)
    library = ctypes.CDLL(str(library_path))
    validated = _configure(library.bnnms_bitnet_packed_linear_avx2_tiled, True)
    prevalidated = _configure(
        library.bnnms_bitnet_packed_linear_avx2_tiled_prevalidated_diagnostic, False
    )

    activations = torch.tensor([[7, -3, 11, -5, 2, 9, -4, 1]], dtype=torch.int32)
    weights = torch.full((2, 8), 0x55, dtype=torch.uint8)
    validated_output = torch.empty((1, 8), dtype=torch.int64)
    prevalidated_output = torch.empty_like(validated_output)
    _call(validated, activations, weights, validated_output, 1, True)
    _call(prevalidated, activations, weights, prevalidated_output, 1, False)
    assert torch.equal(validated_output, prevalidated_output)

    # A reserved symbol introduced after the valid-path check must still fail
    # through the production ABI. The diagnostic ABI intentionally skips it.
    weights[0, 0] = (weights[0, 0] & 0xFC) | 0x03
    with pytest.raises(RuntimeError, match="status 1"):
        _call(validated, activations, weights, validated_output, 1, True)
