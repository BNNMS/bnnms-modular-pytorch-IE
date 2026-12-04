"""Compare direct AVX2 and pinned GGML I2_S dots on matched synthetic vectors."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_bitnet_validation import _build, _configure, _ptr
from resumable_cases import _atomic_write

from bananamilkshakes.core.bitnet_backend import _compiler, _compiler_flags

SHAPES = ((2560, 640), (2560, 2560), (2560, 6912), (6912, 2560))
ROWS = (1, 8, 32, 128)
THREADS = (1, 4, 8)


def _pack_local(symbols):
    out_features, width = symbols.shape
    packed_rows = out_features // 4
    groups = (
        (symbols.to(torch.int16) + 1).to(torch.uint8).reshape(4, packed_rows, width)
    )
    return sum(groups[group] << (2 * group) for group in range(4)).contiguous()


def _pack_i2s(symbols):
    out_features, width = symbols.shape
    # I2_S uses 128-value blocks, with four 32-value groups in each byte lane.
    values = (symbols.to(torch.int16) + 1).reshape(out_features, width // 128, 4, 32)
    shifts = torch.tensor((6, 4, 2, 0), dtype=torch.int16).view(1, 1, 4, 1)
    return (
        (values.bitwise_left_shift(shifts).sum(dim=2).to(torch.uint8))
        .reshape(out_features, width // 4)
        .contiguous()
    )


def _configure_ggml(function):
    function.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    function.restype = None
    return function


def _upstream_tile(
    function, width, packed, activations, output, token, row_start, row_count
):
    byte_offset = row_start * width // 4
    output_pointer = ctypes.cast(
        output[token, row_start:].data_ptr(), ctypes.POINTER(ctypes.c_float)
    )
    function(
        width,
        output_pointer,
        1,
        ctypes.c_void_p(packed.data_ptr() + byte_offset),
        width,
        ctypes.c_void_p(activations[token].data_ptr()),
        0,
        row_count,
    )


def _upstream_linear(function, weights, activations, threads, executor):
    rows, width = activations.shape
    out_features = weights.shape[0]
    result = torch.empty((rows, out_features), dtype=torch.float32)
    tasks = [
        (token, row_start, min(16, out_features - row_start))
        for token in range(rows)
        for row_start in range(0, out_features, 16)
    ]

    def execute(task):
        _upstream_tile(function, width, weights, activations, result, *task)

    if threads == 1:
        for task in tasks:
            execute(task)
    else:
        list(executor.map(execute, tasks))
    return result


def _local_linear(function, activations, weights, out_features, threads, output):
    validation_ns = ctypes.c_int64()
    scheduling_ns = ctypes.c_int64()
    effective = ctypes.c_size_t()
    status = function(
        _ptr(activations, ctypes.POINTER(ctypes.c_int32)),
        _ptr(weights, ctypes.POINTER(ctypes.c_uint8)),
        _ptr(output, ctypes.POINTER(ctypes.c_int64)),
        activations.shape[0],
        activations.shape[1],
        out_features,
        threads,
        ctypes.byref(validation_ns),
        ctypes.byref(scheduling_ns),
        ctypes.byref(effective),
    )
    if status:
        raise RuntimeError(f"local AVX2 native function returned {status}")
    return validation_ns.value, scheduling_ns.value, effective.value


def _call_scalar(function, activations, weights, out_features, output):
    status = function(
        _ptr(activations, ctypes.POINTER(ctypes.c_int32)),
        _ptr(weights, ctypes.POINTER(ctypes.c_uint8)),
        _ptr(output, ctypes.POINTER(ctypes.c_int64)),
        activations.shape[0],
        activations.shape[1],
        out_features,
    )
    if status:
        raise RuntimeError(f"local scalar reference returned {status}")


def run_case(
    upstream, local, scalar, width, out_features, rows, threads, repeats, seed
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    symbols = torch.randint(
        -1, 2, (out_features, width), dtype=torch.int8, generator=generator
    )
    local_weights = _pack_local(symbols)
    i2s_weights = _pack_i2s(symbols)
    q8 = torch.randint(-127, 128, (rows, width), dtype=torch.int8, generator=generator)
    q32 = q8.to(torch.int32).contiguous()
    expected = torch.empty((rows, out_features), dtype=torch.int64)
    local_output = torch.empty_like(expected)
    _call_scalar(scalar, q32, local_weights, out_features, expected)

    with ThreadPoolExecutor(max_workers=threads) as executor:
        upstream_output = _upstream_linear(upstream, i2s_weights, q8, threads, executor)
        corrected = (
            upstream_output - q8.to(torch.int32).sum(dim=1, dtype=torch.int32)[:, None]
        )
        if not torch.equal(corrected, expected.to(torch.float32)):
            raise RuntimeError(
                "pinned upstream I2_S dot failed exact matched-vector parity"
            )
        local_metrics = _local_linear(
            local, q32, local_weights, out_features, threads, local_output
        )
        if not torch.equal(local_output, expected):
            raise RuntimeError(
                "local AVX2 result differs from exact scalar accumulator"
            )

        upstream_samples = []
        local_samples = []
        validation_samples = []
        scheduling_samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            upstream_output = _upstream_linear(
                upstream, i2s_weights, q8, threads, executor
            )
            upstream_samples.append(time.perf_counter_ns() - start)
            start = time.perf_counter_ns()
            local_metrics = _local_linear(
                local, q32, local_weights, out_features, threads, local_output
            )
            local_samples.append(time.perf_counter_ns() - start)
            validation_samples.append(local_metrics[0])
            scheduling_samples.append(local_metrics[1])
            if not torch.equal(
                upstream_output
                - q8.to(torch.int32).sum(dim=1, dtype=torch.int32)[:, None],
                expected.to(torch.float32),
            ) or not torch.equal(local_output, expected):
                raise RuntimeError(
                    "numerical result changed during repeated measurements"
                )

    return {
        "shape": {"input_features": width, "output_features": out_features},
        "input_rows": rows,
        "threads_requested": threads,
        "upstream_threading": "persistent Python ThreadPoolExecutor fans out direct nrc=16 C ABI calls; this is not the ggml graph/OpenMP scheduler",
        "effective_local_workers_observed": local_metrics[2],
        "packed_weight_bytes_local": local_weights.numel(),
        "packed_weight_bytes_i2_s": i2s_weights.numel(),
        "activation_bytes_i2_s": q8.numel(),
        "upstream_native_wall_seconds": {
            "samples": len(upstream_samples),
            "median": statistics.median(upstream_samples) / 1e9,
            "mad": statistics.median(
                abs(value - statistics.median(upstream_samples))
                for value in upstream_samples
            )
            / 1e9,
        },
        "local_native_wall_seconds_including_validation": {
            "samples": len(local_samples),
            "median": statistics.median(local_samples) / 1e9,
            "mad": statistics.median(
                abs(value - statistics.median(local_samples)) for value in local_samples
            )
            / 1e9,
        },
        "local_packed_validation_seconds_median": statistics.median(validation_samples)
        / 1e9,
        "local_scheduling_start_to_first_worker_seconds_median": statistics.median(
            scheduling_samples
        )
        / 1e9,
        "numerical_parity": "exact centered int8 dot equals local int64 accumulator for deterministic random inputs",
        "weight_cache_method": "same isolated projection reused; no cache eviction; weights remain within observed shared L3 capacity",
        "status": "completed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark-results/ie-022b-upstream-i2s.json",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--time-budget-seconds", type=float, default=300)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.time_budget_seconds <= 0:
        parser.error("repeats and time budget must be positive")

    ggml_path = ROOT / ".cache/external-bitnet/BitNet/build/bin/libggml-cpu.so.0.15.3"
    if not ggml_path.exists():
        parser.error(f"Pinned upstream library not found: {ggml_path}")
    build_dir = ROOT / ".cache/ie-022b"
    build_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_path = build_dir / "libbitnet_avx2_prevalidated_diagnostic.so"
    command = _build(diagnostic_path)
    diagnostic_library = ctypes.CDLL(str(diagnostic_path))
    upstream_library = ctypes.CDLL(str(ggml_path))
    upstream = _configure_ggml(upstream_library.ggml_vec_dot_i2_i8_s)
    local = _configure(diagnostic_library.bnnms_bitnet_packed_linear_avx2_tiled, True)
    scalar_library_path = build_dir / "libbitnet_scalar_diagnostic.so"
    compiler = _compiler()
    flags = _compiler_flags("scalar")
    scalar_command = [
        compiler,
        *flags,
        str(ROOT / "native/bitnet_packed_scalar.cpp"),
        "-o",
        str(scalar_library_path),
    ]
    subprocess.run(
        scalar_command, check=True, capture_output=True, text=True, timeout=90
    )
    scalar_library = ctypes.CDLL(str(scalar_library_path))
    scalar = scalar_library.bnnms_bitnet_packed_linear_scalar
    scalar.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    scalar.restype = ctypes.c_int

    source_digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "native/bitnet_packed_avx2_tiled.cpp",
        ROOT / "native/bitnet_packed_scalar.cpp",
        ROOT / "native/bitnet_thread_pool.hpp",
    ):
        source_digest.update(path.read_bytes())
    config = {
        "shapes": SHAPES,
        "rows": ROWS,
        "threads": THREADS,
        "repeats": args.repeats,
        "seed": 22022,
        "upstream_commit": "0b341e582afbf9e1011f24744b554c96a3477eb5",
        "llama_cpp_commit": "390c307752ab78fd8189f359d6954c9ba1be74af",
        "upstream_library_sha256": hashlib.sha256(ggml_path.read_bytes()).hexdigest(),
        "local_source_sha256": source_digest.hexdigest(),
        "toolchain": command[: len(command) - 3],
        "timing": "direct selected ggml_vec_dot_i2_i8_s call vs local AVX2 native ABI, measured wall; Python thread fanout for multiworker upstream direct calls",
    }
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    existing = {}
    if args.output.exists():
        if not args.resume:
            parser.error(f"output exists, pass --resume: {args.output}")
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("identity") != identity:
            parser.error("existing report identity differs")
        existing = {
            item["case_id"]: item
            for item in previous.get("results", [])
            if item.get("status") == "completed"
        }
    report = {
        "schema_version": 1,
        "identity": identity,
        "configuration": config,
        "upstream_library": str(ggml_path.relative_to(ROOT)),
        "upstream_symbol": "ggml_vec_dot_i2_i8_s",
        "upstream_symbol_source": "3rdparty/llama.cpp/ggml/src/ggml-cpu/quants.c",
        "upstream_build_configuration": "pinned Release CMake build; GGML_NATIVE=ON; BITNET_X86_TL2=OFF",
        "local_build_command": command,
        "status": "incomplete",
        "results": list(existing.values()),
        "limitations": [
            "Matched-vector kernel diagnostic excludes architecture input quantization, common model graph operations, GGUF tensor lookup, and the actual ggml persistent graph scheduler.",
            "For 4/8 direct upstream runs, a persistent Python ThreadPoolExecutor fans out nrc=16 calls; it is not equivalent to ggml's scheduler.",
            "Measurements reuse one projection and are warm-cache diagnostics, not model-wide streaming or end-to-end tokens/s.",
            "Only deterministic random Q8/ternary data is accepted after exact parity; adversarial worst-case accumulation is analyzed separately from performance runs.",
        ],
    }
    cases = [
        (width, output, rows, threads)
        for width, output in SHAPES
        for rows in ROWS
        for threads in THREADS
    ]
    started = time.monotonic()
    for index, (width, output, rows, threads) in enumerate(cases, 1):
        case_id = f"{width}:{output}:rows={rows}:threads={threads}"
        if case_id in existing:
            continue
        if time.monotonic() - started >= args.time_budget_seconds:
            report["status"] = "budget_exhausted"
            break
        print(
            f"upstream projection {index}/{len(cases)} {case_id}",
            file=sys.stderr,
            flush=True,
        )
        try:
            result = run_case(
                upstream,
                local,
                scalar,
                width,
                output,
                rows,
                threads,
                args.repeats,
                22022 + index,
            )
        except (RuntimeError, ValueError, TypeError) as error:
            result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        result["case_id"] = case_id
        report["results"].append(result)
        _atomic_write(args.output, report)
    completed_count = sum(
        item.get("status") == "completed" for item in report["results"]
    )
    failed_count = sum(item.get("status") == "failed" for item in report["results"])
    if len(report["results"]) == len(cases):
        report["status"] = (
            "completed" if failed_count == 0 else "completed_with_failures"
        )
    _atomic_write(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "completed": completed_count,
                "failed": failed_count,
                "pending": len(cases) - len(report["results"]),
                "total": len(cases),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
