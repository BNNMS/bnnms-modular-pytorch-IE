"""Isolated validation-versus-prevalidated diagnostic for synthetic packed weights."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from resumable_cases import _atomic_write

from bananamilkshakes.core.bitnet_backend import _compiler, _compiler_flags

CASES = (
    (2560, 2560, 1),
    (2560, 6912, 1),
    (2560, 6912, 32),
    (6912, 2560, 1),
    (6912, 2560, 32),
)


def _configure(function, with_validation_timer):
    pointer_i32 = ctypes.POINTER(ctypes.c_int32)
    pointer_u8 = ctypes.POINTER(ctypes.c_uint8)
    pointer_i64 = ctypes.POINTER(ctypes.c_int64)
    pointer_size = ctypes.POINTER(ctypes.c_size_t)
    arguments = [
        pointer_i32,
        pointer_u8,
        pointer_i64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    if with_validation_timer:
        arguments.append(pointer_i64)
    arguments.extend((pointer_i64, pointer_size))
    function.argtypes = arguments
    function.restype = ctypes.c_int
    return function


def _ptr(tensor, pointer_type):
    return ctypes.cast(tensor.data_ptr(), pointer_type)


def _call(function, activations, weights, output, threads, validated):
    pointer_i64 = ctypes.POINTER(ctypes.c_int64)
    scheduling_ns = ctypes.c_int64()
    effective = ctypes.c_size_t()
    args = [
        _ptr(activations, ctypes.POINTER(ctypes.c_int32)),
        _ptr(weights, ctypes.POINTER(ctypes.c_uint8)),
        _ptr(output, pointer_i64),
        activations.shape[0],
        activations.shape[1],
        output.shape[1],
        threads,
    ]
    validation_ns = ctypes.c_int64()
    if validated:
        args.append(ctypes.byref(validation_ns))
    args.extend((ctypes.byref(scheduling_ns), ctypes.byref(effective)))
    start = time.perf_counter_ns()
    status = function(*args)
    wall_ns = time.perf_counter_ns() - start
    if status:
        raise RuntimeError(f"native diagnostic returned status {status}")
    return (
        wall_ns,
        validation_ns.value if validated else 0,
        scheduling_ns.value,
        effective.value,
    )


def _build(output):
    compiler = _compiler()
    flags = _compiler_flags("avx2_tiled")
    command = [
        compiler,
        *flags,
        "-DBNNMS_ENABLE_PREVALIDATED_DIAGNOSTICS",
        str(ROOT / "native/bitnet_packed_avx2_tiled.cpp"),
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
    return command


def run_case(library, in_features, out_features, rows, threads, repeats, seed):
    validated = _configure(library.bnnms_bitnet_packed_linear_avx2_tiled, True)
    prevalidated = _configure(
        library.bnnms_bitnet_packed_linear_avx2_tiled_prevalidated_diagnostic, False
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    code_groups = torch.randint(
        0,
        3,
        (4, out_features // 4, in_features),
        dtype=torch.uint8,
        generator=generator,
    )
    packed = sum(code_groups[group] << (2 * group) for group in range(4)).contiguous()
    activations = torch.randint(
        -16384, 16385, (rows, in_features), dtype=torch.int32, generator=generator
    )
    out_current = torch.empty((rows, out_features), dtype=torch.int64)
    out_prevalidated = torch.empty_like(out_current)

    # Warm both code paths, then prove exact equality before recording timings.
    _call(validated, activations, packed, out_current, threads, True)
    _call(prevalidated, activations, packed, out_prevalidated, threads, False)
    if not torch.equal(out_current, out_prevalidated):
        raise RuntimeError(
            "prevalidated diagnostic output differs from production validation path"
        )

    current_ns = []
    prevalidated_ns = []
    validation_ns = []
    scheduling_ns = []
    effective_workers = []
    for index in range(repeats):
        # Alternate order to reduce systematic thermal/order bias.
        functions = ((validated, True), (prevalidated, False))
        if index % 2:
            functions = tuple(reversed(functions))
        row = {}
        for function, has_validation in functions:
            measured = _call(
                function,
                activations,
                packed,
                out_current if has_validation else out_prevalidated,
                threads,
                has_validation,
            )
            row["validated" if has_validation else "prevalidated"] = measured
        current_ns.append(row["validated"][0])
        prevalidated_ns.append(row["prevalidated"][0])
        validation_ns.append(row["validated"][1])
        scheduling_ns.append(row["validated"][2])
        effective_workers.append(row["validated"][3])

    max_abs_activation = int(activations.abs().max().item())
    total_bound = in_features * max_abs_activation
    current_median = statistics.median(current_ns)
    skipped_median = statistics.median(prevalidated_ns)
    return {
        "shape": {
            "input_features": in_features,
            "output_features": out_features,
            "rows": rows,
        },
        "native_threads_requested": threads,
        "effective_workers_observed": sorted(set(effective_workers)),
        "packed_weight_bytes_scanned_per_call": packed.numel(),
        "validation_bytes_per_generated_token": packed.numel(),
        "validation_ns_samples": validation_ns,
        "validation_ns_median": statistics.median(validation_ns),
        "validated_native_wall_ns_samples": current_ns,
        "validated_native_wall_ns_median": current_median,
        "prevalidated_native_wall_ns_samples": prevalidated_ns,
        "prevalidated_native_wall_ns_median": skipped_median,
        "validation_removal_wall_delta_ns": current_median - skipped_median,
        "validation_removal_fraction_of_native_call": (current_median - skipped_median)
        / current_median
        if current_median
        else None,
        "scheduling_start_to_first_worker_ns_median": statistics.median(scheduling_ns),
        "activation_abs_max_observed": max_abs_activation,
        "exact_dot_abs_bound_for_observed_activation_bound": total_bound,
        "int32_safe_for_observed_inputs": total_bound <= 2**31 - 1,
        "production_vs_prevalidated_numerical_parity": "exact int64 output match",
        "weight_ownership": "deterministic synthetic tensor held unchanged for the entire run",
        "status": "completed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark-results/ie-022b-validation.json",
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.repeats < 3 or args.threads < 1:
        parser.error("repeats must be at least 3 and threads must be positive")
    build_dir = ROOT / ".cache/ie-022b"
    build_dir.mkdir(parents=True, exist_ok=True)
    library_path = build_dir / "libbitnet_avx2_prevalidated_diagnostic.so"
    command = _build(library_path)
    library = ctypes.CDLL(str(library_path))
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "native/bitnet_packed_avx2_tiled.cpp",
        ROOT / "native/bitnet_thread_pool.hpp",
    ):
        digest.update(path.read_bytes())
    identity = digest.hexdigest()
    previous = {}
    if args.output.exists():
        if not args.resume:
            parser.error(f"output exists, pass --resume: {args.output}")
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        if existing.get("identity") != identity:
            parser.error("report identity differs; select a fresh output path")
        previous = {
            item["case_id"]: item
            for item in existing.get("results", [])
            if item.get("status") == "completed"
        }
    report = {
        "schema_version": 1,
        "identity": identity,
        "source_sha256": digest.hexdigest(),
        "diagnostic_library": str(library_path.relative_to(ROOT)),
        "build_command": command,
        "configuration": {
            "cases": CASES,
            "threads": args.threads,
            "repeats": args.repeats,
            "seed": 22023,
            "timing": "native wall perf_counter_ns; compared validating production ABI with compile-time validation-free diagnostic ABI",
        },
        "results": list(previous.values()),
        "limitations": [
            "Prevalidated path is diagnostic-only, compiled under .cache, and is not loaded by production inference.",
            "Weights remain immutable only by test-harness discipline; this does not prove a production ownership scheme safe.",
            "Isolated projection timings do not estimate complete-model DRAM traffic or end-to-end speedup.",
        ],
        "status": "incomplete",
    }
    for index, (width, output, rows) in enumerate(CASES, 1):
        case_id = f"{width}:{output}:{rows}:threads={args.threads}"
        if case_id in previous:
            continue
        print(
            f"validation diagnostic {index}/{len(CASES)} {case_id}",
            file=sys.stderr,
            flush=True,
        )
        result = run_case(
            library, width, output, rows, args.threads, args.repeats, 22023 + index
        )
        result["case_id"] = case_id
        report["results"].append(result)
        _atomic_write(args.output, report)
    report["status"] = (
        "completed" if len(report["results"]) == len(CASES) else "incomplete"
    )
    _atomic_write(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "completed": len(report["results"]),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
