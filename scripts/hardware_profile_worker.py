"""Bounded subprocess worker for tiny synthetic BitLinear kernel measurements."""

import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def synthetic_projection(rows, width, output_width):
    """Build reproducible mixed symbols in the checkpoint's output-lane layout."""
    import torch

    packed_rows = output_width // 4
    columns = torch.arange(width, dtype=torch.int64)[None, :]
    outputs = torch.arange(output_width, dtype=torch.int64)[:, None]
    symbols = (columns * 7 + outputs * 11 + columns // 3 + outputs // 3) % 3
    packed = torch.zeros((packed_rows, width), dtype=torch.uint8)
    for lane in range(4):
        packed |= symbols[lane * packed_rows : (lane + 1) * packed_rows].to(
            torch.uint8
        ) << (2 * lane)
    tokens = torch.arange(rows, dtype=torch.int64)[:, None]
    inputs = (((columns * 17 + tokens * 23) % 127) - 63).to(torch.bfloat16)
    inputs = inputs / (tokens + 1).to(torch.bfloat16)
    return inputs, packed, torch.ones(1, dtype=torch.bfloat16)


def integer_accumulators(backend, activations, packed, outputs):
    """Invoke the native integer ABI before any float/BF16 output rescaling."""
    import torch

    activations, packed = activations.contiguous(), packed.contiguous()
    result = torch.empty((activations.shape[0], outputs), dtype=torch.int64)
    args = (
        ctypes.cast(activations.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(result.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        activations.shape[0],
        activations.shape[1],
        outputs,
    )
    workers = backend.thread_count if backend.threaded else 1
    effective_workers = ctypes.c_size_t()
    if backend.shared:
        indices = (
            backend._preindexed_weights(packed, packed, activations.shape[1], outputs)
            if backend.preindexed
            else None
        )
        index_pointer = (
            ctypes.cast(indices.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
            if indices is not None
            else None
        )
        status = backend._function(
            *args[:2],
            index_pointer,
            *args[2:],
            workers,
            *([None] * 6),
            ctypes.byref(effective_workers),
        )
    elif backend.lut:
        status = backend._function(
            *args, workers, *([None] * 6), ctypes.byref(effective_workers)
        )
    elif backend.tiled:
        status = backend._function(
            *args, workers, None, None, ctypes.byref(effective_workers)
        )
    elif backend.int32:
        status = backend._function(
            *args,
            workers,
            None,
            None,
            None,
            ctypes.byref(effective_workers),
        )
    else:
        status = backend._function(*args)
    if status:
        raise RuntimeError(f"Synthetic integer kernel failed with status {status}")
    return result


def qualify_projection(backend, inputs, packed, output_width, execute):
    import torch

    if backend is None:
        actual, expected = execute(), execute()
        check = "reference_self_consistency"
    else:
        from bananamilkshakes.core.bitnet import quantize_activations_fixed
        from bananamilkshakes.core.bitnet_backend import resolve_backend

        fixed, _ = quantize_activations_fixed(inputs)
        expected = integer_accumulators(
            resolve_backend("packed-scalar"), fixed, packed, output_width
        )
        actual = integer_accumulators(backend, fixed, packed, output_width)
        check = "exact_integer_accumulators_against_packed_scalar"
    if not torch.equal(actual, expected) or not torch.isfinite(actual).all():
        raise RuntimeError("Synthetic kernel correctness check failed")
    return check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--torch-interop-threads", type=int, default=1)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--input-width", type=int, default=256)
    parser.add_argument("--output-width", type=int, default=128)
    args = parser.parse_args()
    if min(args.threads, args.torch_threads, args.torch_interop_threads) < 1:
        parser.error("Thread counts must be positive")
    import torch

    torch.set_num_threads(args.torch_threads)
    try:
        torch.set_num_interop_threads(args.torch_interop_threads)
    except RuntimeError:
        pass
    setup_started = time.perf_counter()
    if args.backend == "reference":
        from torch.nn import functional

        from bananamilkshakes.core.bitnet import (
            quantize_activations,
            unpack_ternary_weights,
        )

        def execute():
            activations, _ = quantize_activations(inputs)
            weights = unpack_ternary_weights(packed)
            return functional.linear(activations.to(torch.bfloat16), weights) * scale

        backend = None
    else:
        from bananamilkshakes.core.bitnet_backend import resolve_backend

        backend = resolve_backend(args.backend)
        if backend is None:
            raise ValueError("Synthetic kernel profiler requires a native backend")
        if backend.threaded:
            backend.thread_count = args.threads

        def execute():
            return backend.linear(inputs, packed, output_width, scale)

    setup_seconds = time.perf_counter() - setup_started
    width, output_width, rows = args.input_width, args.output_width, args.rows
    if min(rows, width, output_width) < 1 or output_width % 4:
        raise ValueError(
            "Synthetic projection dimensions must be positive and output divisible by four"
        )
    inputs, packed, scale = synthetic_projection(rows, width, output_width)
    correctness_check = qualify_projection(
        backend, inputs, packed, output_width, execute
    )
    execute()  # Warm the actual measured path, including derived indices and rescaling.
    warmup_seconds = time.perf_counter() - setup_started - setup_seconds
    deadline = time.perf_counter() + max(args.budget, 0.01)
    samples = []
    while not samples or (len(samples) < 5 and time.perf_counter() < deadline):
        started = time.perf_counter()
        execute()
        samples.append(time.perf_counter() - started)
        if time.perf_counter() >= deadline:
            break
    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    median = statistics.median(samples)
    mad = statistics.median(abs(value - median) for value in samples)
    from bananamilkshakes.core.bitnet_backend import backend_runtime_metadata

    print(
        json.dumps(
            {
                "metric_kind": "synthetic_kernel_latency",
                "backend": args.backend,
                "shape_class": {
                    "tokens": rows,
                    "input_width": width,
                    "output_width": output_width,
                },
                "native_threads": args.threads,
                "native_runtime": backend_runtime_metadata(args.backend, backend),
                "torch_threads": args.torch_threads,
                "torch_interop_threads": args.torch_interop_threads,
                "setup_seconds": setup_seconds,
                "correctness_check": correctness_check,
                "warmup_seconds": warmup_seconds,
                "warm_samples_seconds": samples,
                "median_seconds": median,
                "p95_seconds": p95,
                "median_absolute_deviation_seconds": mad,
                "population_stddev_seconds": statistics.pstdev(samples),
                "sample_count": len(samples),
                "instrumented": False,
                "logical_packed_weight_bytes_read_estimate": packed.numel(),
                "workspace_bytes_estimate": rows
                * (width * 4 + output_width * (8 + 4 + 4 + 2)),
                "measurement_method": (
                    "uninstrumented perf_counter around reference quantize/unpack/linear"
                    if backend is None
                    else "uninstrumented perf_counter around native-backed linear()"
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
