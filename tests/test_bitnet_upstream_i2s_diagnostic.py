import torch
from benchmark_bitnet_upstream_i2s import _pack_i2s, _pack_local


def test_i2s_diagnostic_packer_matches_ggml_128_value_layout():
    symbols = (torch.arange(128, dtype=torch.int16).reshape(1, 128) % 3) - 1
    packed = _pack_i2s(symbols)
    expected = torch.empty(1, 32, dtype=torch.uint8)
    for lane in range(32):
        expected[0, lane] = sum(
            int(symbols[0, group * 32 + lane] + 1) << (6 - 2 * group)
            for group in range(4)
        )
    assert torch.equal(packed, expected)


def test_local_diagnostic_packer_keeps_four_output_rows_per_byte():
    symbols = torch.arange(4 * 16, dtype=torch.int16).reshape(4, 16) % 3 - 1
    packed = _pack_local(symbols)
    for group in range(4):
        expected = (symbols[group] + 1).to(torch.uint8)
        actual = ((packed[0] >> (2 * group)) & 0x03).to(torch.uint8)
        assert torch.equal(actual, expected)
