import pytest
from scripts.compare_bitnet_shared_quantization import compare_reports


def _row(*, output_hash="out"):
    return {
        "backend_requested": "packed-avx2-int32-threaded",
        "native_threads_requested": 4,
        "torch_threads_requested": 1,
        "actual_prompt_tokens": 32,
        "actual_generated_tokens": 16,
        "prompt_token_ids_sha256": "prompt",
        "greedy_output_token_ids_sha256": output_hash,
    }


def _reports(unshared_row=None, shared_row=None):
    return (
        {
            "model": "cached-model",
            "shared_activation_quantization": False,
            "results": [_row() if unshared_row is None else unshared_row],
        },
        {
            "model": "cached-model",
            "shared_activation_quantization": True,
            "results": [_row() if shared_row is None else shared_row],
        },
    )


def test_compare_reports_requires_same_prompt_and_greedy_token_hashes():
    unshared, shared = _reports()
    result = compare_reports(unshared, shared)
    assert result["exact_match"] is True
    assert result["comparisons"][0]["status"] == "exact_match"

    unshared, shared = _reports(shared_row=_row(output_hash="different"))
    result = compare_reports(unshared, shared)
    assert result["exact_match"] is False
    assert result["comparisons"][0]["status"] == "mismatch"


def test_compare_reports_distinguishes_missing_hashes_and_mismatched_models():
    missing_row = _row()
    missing_row["greedy_output_token_ids_sha256"] = None
    unshared, shared = _reports(unshared_row=missing_row)
    result = compare_reports(unshared, shared)
    assert result["comparisons"][0]["status"] == "missing_report_or_token_hash"
    assert result["exact_match"] is False

    unshared, shared = _reports()
    shared["model"] = "other-model"
    with pytest.raises(ValueError, match="different model"):
        compare_reports(unshared, shared)
