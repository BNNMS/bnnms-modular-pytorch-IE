import json
from types import SimpleNamespace

import pytest
import torch
from scripts.benchmark_bitnet import thread_configurations
from scripts.bitnet_threads import resolve_thread_counts
from scripts.run_bitnet import (
    _decode_update,
    _final_decode,
    _resolve_placement,
    _until_eos,
    _write_stats,
)


class ByteTokenizer:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and clean_up_tokenization_spaces is False
        return {1: "\ufffd", 2: "é", 3: "éx"}[ids[-1]]


def test_stream_decoder_defers_partial_utf8_and_emits_unicode():
    tokenizer = ByteTokenizer()
    assert _decode_update(tokenizer, [1], "") == ("", "")
    assert _decode_update(tokenizer, [1, 2], "") == ("é", "é")
    assert _decode_update(tokenizer, [1, 2, 3], "é") == ("x", "éx")
    assert _final_decode(tokenizer, [1]) == ""


def test_stream_stops_after_eos():
    stream = (torch.tensor([[token]]) for token in [5, 2, 9])
    assert [int(token[0, 0]) for token in _until_eos(stream, {2})] == [5, 2]


def test_statistics_json_serialization(tmp_path):
    stats = {"seconds": 1.25, "peak_ram": None, "prompt_tokens": 8}
    path = tmp_path / "stats.json"
    _write_stats(stats, path)
    assert json.loads(path.read_text(encoding="utf-8")) == stats


def test_execution_placement_preserves_defaults_and_accepts_hybrid():
    common = {
        "device": "cpu",
        "backend": "reference",
        "prefill_device": None,
        "decode_device": None,
        "prefill_backend": None,
        "decode_backend": None,
        "release_prefill_model_after_prefill": False,
    }
    assert _resolve_placement(SimpleNamespace(**common)) is None
    hybrid = _resolve_placement(
        SimpleNamespace(
            **(
                common
                | {
                    "prefill_device": "rocm",
                    "decode_backend": "packed-avx2-threaded",
                }
            )
        )
    )
    assert hybrid["hybrid"] is True
    assert hybrid["prefill_device"] == "rocm"
    assert hybrid["decode_device"] == "cpu"


def test_execution_placement_rejects_unsupported_splits():
    common = {
        "device": "cpu",
        "backend": "reference",
        "prefill_device": "cuda",
        "decode_device": "cpu",
        "prefill_backend": "packed-avx2-threaded",
        "decode_backend": "reference",
        "release_prefill_model_after_prefill": False,
    }
    with pytest.raises(ValueError, match="GPU BitNet prefill"):
        _resolve_placement(SimpleNamespace(**common))
    common["prefill_backend"] = "reference"
    common["prefill_device"] = "cpu"
    common["decode_device"] = "cuda"
    with pytest.raises(ValueError, match="Supported placement"):
        _resolve_placement(SimpleNamespace(**common))


def test_thread_options_keep_legacy_alias_and_allow_independent_overrides():
    args = SimpleNamespace(
        threads=4,
        native_threads=None,
        torch_threads=2,
        torch_interop_threads=1,
    )
    assert resolve_thread_counts(args, 8) == (4, 2, 1)
    args.native_threads = 6
    assert resolve_thread_counts(args, 8) == (6, 2, 1)
    args.native_threads = 0
    with pytest.raises(ValueError, match="positive"):
        resolve_thread_counts(args, 8)


def test_benchmark_thread_pairs_support_exact_matrix_and_legacy_alias():
    args = SimpleNamespace(
        thread_configs=["1:1", "4:2", "8:8"],
        threads=None,
        native_threads=None,
        torch_threads=None,
    )
    assert thread_configurations(args, 8) == [(1, 1), (4, 2), (8, 8)]
    args.thread_configs = None
    args.threads = [1, 2, 4]
    assert thread_configurations(args, 8) == [(1, 1), (2, 2), (4, 4)]
    args.threads = None
    args.native_threads = [4, 8]
    args.torch_threads = [1]
    assert thread_configurations(args, 8) == [(4, 1), (8, 1)]
    args.threads = [1, 2, 4]
    args.native_threads = [4]
    args.torch_threads = None
    assert thread_configurations(args, 8) == [(4, 1), (4, 2), (4, 4)]
