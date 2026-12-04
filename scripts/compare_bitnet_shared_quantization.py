"""Compare resumable BitNet reports for exact greedy-token parity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from resumable_cases import _atomic_write

CASE_FIELDS = (
    "backend_requested",
    "native_threads_requested",
    "torch_threads_requested",
    "actual_prompt_tokens",
    "actual_generated_tokens",
)


def _case_key(row):
    return tuple(row.get(name) for name in CASE_FIELDS)


def compare_reports(unshared, shared):
    """Match workload cells and compare only token counts and hashes."""
    if unshared.get("shared_activation_quantization") is not False:
        raise ValueError("Baseline report must have shared activation quantization off")
    if shared.get("shared_activation_quantization") is not True:
        raise ValueError("Candidate report must have shared activation quantization on")
    if unshared.get("model") != shared.get("model"):
        raise ValueError("Reports refer to different model paths")

    baseline_rows = {_case_key(row): row for row in unshared.get("results", [])}
    candidate_rows = {_case_key(row): row for row in shared.get("results", [])}
    comparisons = []
    for key in sorted(baseline_rows.keys() | candidate_rows.keys(), key=str):
        baseline = baseline_rows.get(key)
        candidate = candidate_rows.get(key)
        missing = baseline is None or candidate is None
        prompt_matches = (
            not missing
            and baseline.get("prompt_token_ids_sha256") is not None
            and baseline.get("prompt_token_ids_sha256")
            == candidate.get("prompt_token_ids_sha256")
        )
        output_matches = (
            not missing
            and baseline.get("greedy_output_token_ids_sha256") is not None
            and baseline.get("greedy_output_token_ids_sha256")
            == candidate.get("greedy_output_token_ids_sha256")
        )
        hashes_present = (
            not missing
            and baseline.get("prompt_token_ids_sha256") is not None
            and candidate.get("prompt_token_ids_sha256") is not None
            and baseline.get("greedy_output_token_ids_sha256") is not None
            and candidate.get("greedy_output_token_ids_sha256") is not None
        )
        status = (
            "missing_report_or_token_hash"
            if not hashes_present
            else "exact_match"
            if prompt_matches and output_matches
            else "mismatch"
        )
        comparisons.append(
            {
                "workload": dict(zip(CASE_FIELDS, key, strict=True)),
                "status": status,
                "prompt_token_ids_sha256": baseline.get("prompt_token_ids_sha256")
                if baseline
                else None,
                "unshared_output_token_ids_sha256": baseline.get(
                    "greedy_output_token_ids_sha256"
                )
                if baseline
                else None,
                "shared_output_token_ids_sha256": candidate.get(
                    "greedy_output_token_ids_sha256"
                )
                if candidate
                else None,
            }
        )
    return {
        "schema_version": 1,
        "model": unshared.get("model"),
        "unshared_report": unshared.get("source_report"),
        "shared_report": shared.get("source_report"),
        "comparisons": comparisons,
        "exact_match": bool(comparisons)
        and all(item["status"] == "exact_match" for item in comparisons),
        "content_persistence": "Only hashes and counts; no prompt or generated text/token IDs are stored.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unshared", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--json", action="store_true")
    output_mode.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    try:
        unshared = json.loads(args.unshared.read_text(encoding="utf-8"))
        shared = json.loads(args.shared.read_text(encoding="utf-8"))
        unshared["source_report"] = str(args.unshared)
        shared["source_report"] = str(args.shared)
        report = compare_reports(unshared, shared)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    _atomic_write(args.output, report)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    elif args.debug:
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
    else:
        exact = sum(item["status"] == "exact_match" for item in report["comparisons"])
        print(
            f"Greedy-token parity: {exact}/{len(report['comparisons'])} cases exact; "
            f"report={args.output}",
            file=sys.stderr,
        )
    return 0 if report["exact_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
