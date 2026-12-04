"""Bounded model-free packed AVX2 projection profiling."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from resumable_cases import _atomic_write

SHAPES = ((2560, 640), (2560, 2560), (2560, 6912), (6912, 2560))
ROWS = (1, 8, 32, 128)
THREADS = (1, 4, 8)


def _identity(config):
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _mad(values):
    median = statistics.median(values)
    return statistics.median(abs(value - median) for value in values)


def run_case(in_features, out_features, rows, threads, repeats, seed, backend_name):
    from hardware_profile_worker import integer_accumulators

    from bananamilkshakes.core.bitnet import quantize_activations_fixed
    from bananamilkshakes.core.bitnet_backend import resolve_backend

    generator = torch.Generator(device="cpu").manual_seed(seed)
    packed_rows = out_features // 4
    codes = torch.randint(
        0,
        3,
        (4, packed_rows, in_features),
        dtype=torch.uint8,
        generator=generator,
    )
    packed = sum(codes[group] << (group * 2) for group in range(4))
    from bananamilkshakes.core.bitnet import validate_packed_ternary_weights

    validate_packed_ternary_weights(packed)
    inputs = torch.randn(rows, in_features, dtype=torch.bfloat16, generator=generator)
    quantized_activations, _ = quantize_activations_fixed(inputs)
    max_abs_activation = int(quantized_activations.abs().max().item())
    scale = torch.ones(1, dtype=torch.bfloat16)
    backend = resolve_backend(backend_name)
    backend.thread_count = threads
    scalar = resolve_backend("packed-scalar")
    scalar_output = scalar.linear(inputs, packed, out_features, scale)
    expected_accumulators = integer_accumulators(
        scalar, quantized_activations, packed, out_features
    )
    actual_accumulators = integer_accumulators(
        backend, quantized_activations, packed, out_features
    )
    if not torch.equal(expected_accumulators, actual_accumulators):
        raise RuntimeError("Exact integer accumulators differ from scalar INT64")

    started = time.perf_counter()
    first_output = backend.linear(inputs, packed, out_features, scale)
    if not torch.equal(scalar_output, first_output):
        raise RuntimeError("AVX2 output differs from exact scalar accumulation")
    effective_workers_observed = backend.effective_worker_count
    first_dispatch_seconds = time.perf_counter() - started
    profiled_wall = []
    unprofiled_wall = []
    profiles = []
    for index in range(repeats):
        profile = {
            "packed_validation_seconds": 0.0,
            "thread_scheduling_seconds": 0.0,
            "activation_quantization_seconds": 0.0,
            "output_rescaling_seconds": 0.0,
            "native_worker_count": 1,
        }
        measurements = {}
        calls = (
            (("unprofiled", None), ("profiled", profile))
            if index % 2 == 0
            else (("profiled", profile), ("unprofiled", None))
        )
        for label, timing_profile in calls:
            started = time.perf_counter()
            output = backend.linear(
                inputs, packed, out_features, scale, profile_timings=timing_profile
            )
            measurements[label] = time.perf_counter() - started
            if not torch.equal(output, first_output):
                raise RuntimeError(f"{label} synthetic output changed")
        unprofiled_wall.append(measurements["unprofiled"])
        profiled_wall.append(measurements["profiled"])
        profiles.append(profile)

    return {
        "shape": {"input_features": in_features, "output_features": out_features},
        "input_rows": rows,
        "native_threads_requested": threads,
        "backend": backend_name,
        "int32_eligibility_fallbacks": backend.int32_fallback_count,
        "effective_workers_observed": effective_workers_observed,
        "packed_weight_bytes": packed.numel(),
        "activation_bytes": inputs.numel() * inputs.element_size(),
        "first_dispatch_wall_seconds": first_dispatch_seconds,
        "profiled_linear_wall_seconds": {
            "samples": len(profiled_wall),
            "median": statistics.median(profiled_wall),
            "mad": _mad(profiled_wall),
        },
        "unprofiled_linear_wall_seconds": {
            "samples": len(unprofiled_wall),
            "median": statistics.median(unprofiled_wall),
            "mad": _mad(unprofiled_wall),
        },
        "profiling_instrumentation_wall_delta_seconds": statistics.median(
            profiled - unprofiled
            for profiled, unprofiled in zip(profiled_wall, unprofiled_wall, strict=True)
        ),
        "observed_quantized_activation_abs_max": max_abs_activation,
        "exact_integer_dot_abs_bound_for_observed_batch": in_features
        * max_abs_activation,
        "int32_safe_for_observed_batch_bound": in_features * max_abs_activation
        <= 2**31 - 1,
        "profiled_component_medians_seconds": {
            key: statistics.median(item[key] for item in profiles)
            for key in (
                "activation_quantization_seconds",
                "packed_validation_seconds",
                "thread_scheduling_seconds",
                "output_rescaling_seconds",
            )
        },
        "numerical_parity": "exact raw integer accumulator and rescaled output match against scalar INT64 for the complete batch",
        "weight_cache_method": "same synthetic projection reused; cache eviction not controlled",
        "status": "completed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark-results/ie-022b-projections.json",
    )
    parser.add_argument("--time-budget-seconds", type=float, default=480.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shapes", nargs="+", metavar="KxN")
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--threads", nargs="+", type=int)
    parser.add_argument(
        "--backend",
        choices=(
            "packed-avx2-threaded",
            "packed-avx2-int32-threaded",
            "packed-avx2-int32-reuse-threaded",
        ),
        default="packed-avx2-threaded",
    )
    args = parser.parse_args()
    if args.time_budget_seconds <= 0 or args.repeats < 1:
        parser.error("time budget and repeats must be positive")

    if args.shapes:
        try:
            shapes = tuple(
                tuple(int(dimension) for dimension in value.lower().split("x"))
                for value in args.shapes
            )
        except ValueError as error:
            parser.error(f"Projection shapes must use KxN syntax: {error}")
        if any(len(shape) != 2 or min(shape) < 1 or shape[1] % 4 for shape in shapes):
            parser.error("Projection shapes require positive K and N divisible by four")
    else:
        shapes = SHAPES
    rows_to_run = tuple(args.rows) if args.rows else ROWS
    threads_to_run = tuple(args.threads) if args.threads else THREADS
    if (
        not rows_to_run
        or any(row not in ROWS for row in rows_to_run)
        or not threads_to_run
        or any(thread not in THREADS for thread in threads_to_run)
    ):
        parser.error("Rows must be in 1/8/32/128 and threads in 1/4/8")

    cases = [
        {
            "input_features": width,
            "output_features": output,
            "rows": rows,
            "threads": threads,
            "backend": args.backend,
        }
        for width, output in shapes
        for rows in rows_to_run
        for threads in threads_to_run
    ]
    config = {
        "shapes": [list(shape) for shape in shapes],
        "rows": rows_to_run,
        "threads": threads_to_run,
        "backend": args.backend,
        "repeats": args.repeats,
        "seed": 22022,
        "timing": "paired perf_counter around backend.linear with native profiling disabled or enabled",
        "software_identity": "sha256 of script, backend implementation, quantizer, and native AVX2 sources",
    }
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "src/bananamilkshakes/core/bitnet.py",
        ROOT / "src/bananamilkshakes/core/bitnet_backend.py",
        ROOT / "native/bitnet_packed_avx2_tiled.cpp",
        ROOT / "native/bitnet_packed_avx2_int32.cpp",
        ROOT / "native/bitnet_thread_pool.hpp",
    ):
        digest.update(path.read_bytes())
    config["source_sha256"] = digest.hexdigest()
    identity = _identity(config)
    existing = {}
    previous_elapsed = 0.0
    if args.output.exists():
        if not args.resume:
            parser.error(f"output exists, pass --resume: {args.output}")
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("identity") != identity:
            parser.error("existing report identity differs, choose a new output")
        previous_elapsed = previous.get("elapsed_seconds", 0.0)
        existing = {
            row["case_id"]: row
            for row in previous.get("results", [])
            if row.get("status") == "completed"
        }

    report = {
        "schema_version": 1,
        "identity": identity,
        "configuration": config,
        "results": list(existing.values()),
        "status": "incomplete",
        "started_unix_seconds": time.time(),
        "time_budget_seconds": args.time_budget_seconds,
        "profiling_instrumentation": "Python perf_counter plus native validation and scheduling timers",
        "limitations": [
            "Synthetic isolated projections are not full-model latency estimates.",
            "Repeated weights model a warm/reused projection; cache eviction and cold DRAM are uncontrolled.",
            "The first dispatch is recorded but may include worker initialization and library loading.",
            "Every complete measured batch is checked against exact scalar int64 accumulation before timed repetitions.",
            "No upstream kernel is run in this harness; source-level mapping is reported separately.",
        ],
    }
    started = time.monotonic()
    for case_index, case in enumerate(cases, start=1):
        case_id = json.dumps(case, sort_keys=True)
        if case_id in existing:
            continue
        elapsed = previous_elapsed + time.monotonic() - started
        if elapsed >= args.time_budget_seconds:
            report["status"] = "budget_exhausted"
            break
        print(
            f"projection {case_index}/{len(cases)} {case['input_features']}x"
            f"{case['output_features']} rows={case['rows']} threads={case['threads']}",
            file=sys.stderr,
            flush=True,
        )
        try:
            row = run_case(
                case["input_features"],
                case["output_features"],
                case["rows"],
                case["threads"],
                args.repeats,
                seed=22022 + case_index,
                backend_name=args.backend,
            )
        except (RuntimeError, ValueError, TypeError) as error:
            row = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        row["case_id"] = case_id
        row["case_elapsed_seconds"] = (
            previous_elapsed + time.monotonic() - started - elapsed
        )
        report["results"].append(row)
        _atomic_write(args.output, report)
    else:
        report["status"] = "completed"
    if len(report["results"]) == len(cases) and all(
        row.get("status") == "completed" for row in report["results"]
    ):
        report["status"] = "completed"
    elif report["status"] != "budget_exhausted":
        report["status"] = "incomplete_with_failures"
    report["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
    _atomic_write(args.output, report)
    print(
        f"Projection diagnostics: {sum(row.get('status') == 'completed' for row in report['results'])}/{len(cases)} cases; {report['status']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
