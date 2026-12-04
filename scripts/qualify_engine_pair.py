"""Qualify two local engine source trees with bounded A/B/B/A runs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .benchmark_engine import OUTPUT_DIR, ROOT, output_path
else:
    from benchmark_engine import OUTPUT_DIR, ROOT, output_path

ORDER = ("a1", "b1", "b2", "a2")


def identity(report):
    environment = report["environment"]
    settings = tuple(
        environment[key]
        for key in ("device", "device_name", "pytorch", "hip", "cpu_threads")
    )
    adapters = {
        mode: info["checkpoint_sha256"] for mode, info in report["adapters"].items()
    }
    return (
        settings,
        report["config"],
        report["input_tokens_sha256"],
        report["foundation"],
        adapters,
    )


def qualify(reports):
    expected = identity(reports["a1"])
    if any(identity(report) != expected for report in reports.values()):
        raise ValueError(
            "Paired runs disagree on device, configuration, input, or checkpoint identity"
        )
    hashes = {
        label: report["engine_source_sha256"] for label, report in reports.items()
    }
    if (
        hashes["a1"] != hashes["a2"]
        or hashes["b1"] != hashes["b2"]
        or hashes["a1"] == hashes["b1"]
    ):
        raise ValueError("Expected two stable, distinct engine source hashes")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=OUTPUT_DIR / "ie006-baseline-src"
    )
    parser.add_argument("--candidate", type=Path, default=ROOT / "src")
    parser.add_argument("--device", choices=("cpu", "cuda", "rocm"), default="rocm")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument(
        "--label", required=True, help="unique output label under benchmark-results/"
    )
    args = parser.parse_args()
    sources = {"a": args.baseline.resolve(), "b": args.candidate.resolve()}
    for source in sources.values():
        if not (source / "bananamilkshakes" / "__init__.py").is_file():
            parser.error(f"Expected an engine package under {source}")
    if not args.label or not all(
        c.isascii() and (c.isalnum() or c in "_-") for c in args.label
    ):
        parser.error(
            "Use an output label containing only ASCII letters, digits, dashes, or underscores"
        )
    if args.warmup < 2 or args.iterations < 4:
        parser.error(
            "Paired qualification requires at least two warmups and four measured iterations"
        )
    manifest = output_path(OUTPUT_DIR / f"{args.label}-pair.json")
    paths = {
        label: output_path(OUTPUT_DIR / f"{args.label}-{label}.json") for label in ORDER
    }
    if manifest.exists() or any(
        path.exists() or path.with_suffix(".txt").exists() for path in paths.values()
    ):
        parser.error("Choose a fresh output label")
    reports = {}
    for label, path in paths.items():
        command = [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_engine.py"),
            "--device",
            args.device,
            "--warmup",
            str(args.warmup),
            "--iterations",
            str(args.iterations),
            "--decode-tokens",
            "6",
            "--sessions",
            "3",
            "--diagnose",
            "lora",
            "--output",
            str(path),
        ]
        result = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(sources[label[0]])},
            check=False,
        )
        if result.returncode:
            raise SystemExit(result.returncode)
        reports[label] = json.loads(path.read_text())
    try:
        hashes = qualify(reports)
    except ValueError as error:
        parser.error(str(error))
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "order": ORDER,
                "reports": {label: path.name for label, path in paths.items()},
                "engine_source_sha256": hashes,
                "settings_verified": True,
            },
            stream,
            indent=2,
        )
        stream.write("\n")
    print(
        f"Verified matching inputs and settings across both revisions. Saved {manifest.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
