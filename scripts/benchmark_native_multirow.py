"""Measure whether native packed BitNet linear backends benefit from processing
multiple activation rows together.

This does not implement any optimization. For every backend and row count it runs
one batched ``linear`` call and compares it against the equivalent set of
independent single-row ``linear`` calls, using identical weights, activations,
backend, and thread configuration. The comparison reports the aggregate
activation-rows-per-second for each path plus their relative speedup.

Numerical parity is verified before timing: the batched result must equal the
per-row reference exactly, otherwise the latency comparison would be meaningless.

Representative projection dimensions come from the BitNet model configuration:
``hidden_size = 2560`` output rows and ``intermediate_size = 6912`` input width,
matching ``BitNetConfig`` (head_dim 64). All four prioritized backends are
covered -- packed AVX2, threaded packed AVX2, packed AVX2 INT32, and threaded
packed AVX2 INT32 -- and unavailable backends are reported explicitly without
compiling or installing anything.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

# Representative BitNet projection dimensions from BitNetConfig.
IN_FEATURES = 6912  # intermediate_size / input width
OUT_FEATURES = 2560  # hidden_size / output rows
ROW_COUNTS = (1, 2, 4, 8)
REPEATS = 9
WARMUP = 3
SEED = 1337
THREADS = 2  # bounded to avoid contention with Luna 1 and Luna 2


def _pack_ternary(in_features, out_features, generator):
    """Build a valid packed ternary weight in the four-values-per-byte layout.

    Each uint8 byte interleaves four output-row codes (nibbles); only bits used
    by the kernel are exercised here.
    """
    packed_rows = out_features // 4
    codes = torch.randint(
        0,
        3,
        (4, packed_rows, in_features),
        dtype=torch.uint8,
        generator=generator,
    )
    return sum(code << (group * 2) for group, code in enumerate(codes))


def _medians(values):
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    return {"median": median, "mad": mad}


def measure(backend, row_count, threads):
    """Return batched vs independent latency and throughput for one row count.

    An 'activation row' is one input vector (one token's worth of inputs),
    producing OUT_FEATURES output values. Throughput is measured as:
    activation_rows_per_second = invocation_count * batch_size / elapsed_seconds
    """
    generator = torch.Generator().manual_seed(SEED)
    packed = _pack_ternary(IN_FEATURES, OUT_FEATURES, generator)
    activations = torch.randn(
        row_count, IN_FEATURES, dtype=torch.bfloat16, generator=generator
    )
    weight_scale = torch.ones(1, dtype=torch.bfloat16)
    backend.thread_count = threads

    # Numerical parity gate: batched must equal per-row reference exactly.
    expected = torch.cat(
        [
            backend.linear(
                activations[i : i + 1].contiguous(),
                packed,
                OUT_FEATURES,
                weight_scale,
            )
            for i in range(row_count)
        ],
        dim=0,
    )
    batched = backend.linear(
        activations.contiguous(), packed, OUT_FEATURES, weight_scale
    )
    if not torch.equal(batched, expected):
        raise RuntimeError("Batched output differs from per-row reference")

    def _latency(func):
        values = []
        for _ in range(WARMUP):
            func()
        started = time.perf_counter()
        for _ in range(REPEATS):
            func()
        elapsed = time.perf_counter() - started
        values.append(elapsed / REPEATS)
        return values

    from functools import partial

    # Batch size = row_count (number of tokens/activation rows per call)
    batch_size = row_count
    activation_bytes = activations.numel() * activations.element_size()
    packed_weight_bytes = packed.numel() * packed.element_size()

    batched_values = _latency(
        lambda: backend.linear(
            activations.contiguous(), packed, OUT_FEATURES, weight_scale
        )
    )
    batched_median = _medians(batched_values)["median"]
    batched_mad = _medians(batched_values)["mad"]

    independent_medians = [
        _medians(
            _latency(
                partial(
                    backend.linear,
                    activations[i : i + 1],
                    packed,
                    OUT_FEATURES,
                    weight_scale,
                )
            )
        )
        for i in range(row_count)
    ]

    total = sum(median for median in (med["median"] for med in independent_medians))
    independent_total_mad = statistics.median(
        abs(med["median"] - total) for med in independent_medians
    )

    # Correct throughput calculation:
    # - batched_throughput: activation rows processed per second in batched mode
    # - independent_throughput: activation rows processed per second in independent mode
    # Each REPEAT call processes `batch_size` activation rows
    repeats = REPEATS
    batched_throughput = (repeats * batch_size) / batched_median
    independent_throughput = (repeats * batch_size) / total

    # Speedup: how many times faster is batched compared to independent?
    # speedup = batched_throughput / independent_throughput = independent_latency / batched_latency
    speedup = (
        (batched_throughput / independent_throughput)
        if independent_throughput
        else float("inf")
    )

    return {
        "rows": row_count,
        "batched_seconds": {"median": batched_median, "mad": batched_mad},
        "total_independent_seconds": {
            "median": total,
            "mad": independent_total_mad,
        },
        "activation_rows_per_second_batched": round(batched_throughput, 1),
        "activation_rows_per_second_independent": round(independent_throughput, 1),
        "relative_speedup": round(speedup, 2),
        "packed_weight_bytes": packed_weight_bytes,
        "activation_bytes": activation_bytes,
    }


BACKENDS = [
    ("packed-avx2", False),
    ("packed-avx2-threaded", True),
    ("packed-avx2-int32", True),
    ("packed-avx2-int32-threaded", True),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=THREADS, help="Thread count")
    args = parser.parse_args()

    results = {}
    for name, threaded in BACKENDS:
        try:
            from bananamilkshakes.core.bitnet_backend import resolve_backend

            backend = resolve_backend(name)
        except Exception as error:  # noqa: BLE001 - report any resolution failure
            print(f"backend={name} status=UNAVAILABLE reason={error}")
            continue

        row_results = []
        for row_count in ROW_COUNTS:
            row_results.append(measure(backend, row_count, args.threads))

        aggregate_batched = statistics.median(
            [row["activation_rows_per_second_batched"] for row in row_results]
        )
        aggregate_independent = statistics.median(
            [row["activation_rows_per_second_independent"] for row in row_results]
        )

        print(f"\n== {name} ==")
        print(f"threads={args.threads} int32={threaded}")
        for row in row_results:
            print(
                f"  rows={row['rows']}  "
                f"batched_lat={row['batched_seconds']['median']:.4f}s "
                f"batched_mad={row['batched_seconds']['mad']:.4f}s "
                f"indep_total={row['total_independent_seconds']['median']:.4f}s "
                f"throughput_batched={row['activation_rows_per_second_batched']} "
                f"throughput_independent={row['activation_rows_per_second_independent']}  "
                f"speedup={row['relative_speedup']}x"
            )
        results[name] = (row_results, aggregate_batched, aggregate_independent)

    if not results:
        raise SystemExit("All prioritized backends were unavailable this run.")

    best_batched = max(results.values(), key=lambda entry: entry[1])[0][0]
    best_independent = max(results.values(), key=lambda entry: entry[2])[0][0]
    if best_batched and best_independent:
        print(
            f"\nbest_batched_rows_per_sec={best_batched['activation_rows_per_second_batched']}  "
            f"best_independent_rows_per_sec={best_independent['activation_rows_per_second_independent']}"
        )


if __name__ == "__main__":
    main()
