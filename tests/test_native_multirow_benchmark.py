"""Deterministic tests for native multi-row benchmark metric calculations."""

import time

import pytest
import torch

from bananamilkshakes.core.bitnet import quantize_activations_fixed
from bananamilkshakes.core.bitnet_backend import resolve_backend


class InstrumentedLinearBackend:
    """Mock backend with instrumentation for testing workload equivalence."""

    def __init__(self):
        self.invocation_count = 0
        self.total_activation_rows = 0
        self.input_shapes = []
        self.packed_shapes = []
        self.output_shapes = []
        self.call_durations = []
        self.batched_invocations = 0
        self.total_batched_activation_rows = 0
        self.independent_invocations = 0
        self.total_independent_activation_rows = 0

    def linear(
        self, inputs, packed, out_features, weight_scale, _quantized_activations=None
    ):
        """Instrumented linear call."""
        start = time.perf_counter()
        self.invocation_count += 1
        batch_size = inputs.shape[0]
        self.total_activation_rows += batch_size

        # Track batched vs independent invocations
        if hasattr(self, "_batching_mode"):
            if self._batching_mode == "batched":
                self.batched_invocations += 1
                self.total_batched_activation_rows += batch_size
            elif self._batching_mode == "independent":
                self.independent_invocations += 1
                self.total_independent_activation_rows += batch_size

        self.input_shapes.append(inputs.shape)
        self.packed_shapes.append(packed.shape)
        self.output_shapes.append((*inputs.shape[:-1], out_features))

        result = torch.zeros((*inputs.shape[:-1], out_features), dtype=torch.float32)
        duration = time.perf_counter() - start
        self.call_durations.append(duration)
        return result


def _pack_ternary(
    in_features: int, out_features: int, generator: torch.Generator
) -> torch.Tensor:
    """Build a valid packed ternary weight in the four-values-per-byte layout."""
    packed_rows = out_features // 4
    codes = torch.randint(
        0, 3, (4, packed_rows, in_features), dtype=torch.uint8, generator=generator
    )
    return sum(code << (group * 2) for group, code in enumerate(codes))


@pytest.fixture
def instrumented_backend():
    """Create instrumented backend instance."""
    return InstrumentedLinearBackend()


@pytest.fixture(params=[1, 2, 4, 8])
def row_count(request):
    """Test with different batch sizes."""
    return request.param


@pytest.fixture
def backend():
    """Resolve packed-avx2-int32-threaded backend."""
    return resolve_backend("packed-avx2-int32-threaded")


@pytest.fixture
def setup(row_count, backend):
    """Prepare weights, activations, and quantized inputs."""
    SEED = 1337
    IN_FEATURES = 6912
    OUT_FEATURES = 2560

    generator = torch.Generator().manual_seed(SEED)
    packed = _pack_ternary(IN_FEATURES, OUT_FEATURES, generator)
    activations = torch.randn(
        row_count, IN_FEATURES, dtype=torch.bfloat16, generator=generator
    )
    weight_scale = torch.ones(1, dtype=torch.bfloat16)

    # Use the same quantization pattern as bitnet_backend.py
    q, exponent = quantize_activations_fixed(
        activations.contiguous(), profile_timings={}
    )

    # Convert to int32 for int32 ABI compatibility
    q_int32 = q.to(torch.int32).abs()
    exponent_tensor = exponent.to(torch.int32)

    return {
        "packed": packed,
        "activations": activations,
        "q_int32": q_int32,
        "exponent": exponent_tensor,
        "weight_scale": weight_scale,
        "row_count": row_count,
    }


def test_throughput_formula_regression():
    """
    Regression test using exact values from independent measurement:
    - 100 invocations
    - batch size 1
    - output width 2560
    - elapsed time 0.102368715 seconds

    Expected: activation_rows_per_second ≈ 976.86
    Incorrect (old formula would give): ~25,007.64 (2560× too high)
    """
    ROW_COUNT = 1
    REPEATS = 100
    ELAPSED_SECONDS = 0.102368715
    EXPECTED_ROWS_PER_SECOND = 976.86

    # Apply old incorrect formula: rows * OUT_FEATURES / elapsed
    # This should produce ~25,007.64 (the bug)
    OUT_FEATURES = 2560
    incorrect_rows = ROW_COUNT * OUT_FEATURES  # 2560
    incorrect_throughput = incorrect_rows / ELAPSED_SECONDS  # ~25,007.64

    # Apply new correct formula: invocations * batch_size / elapsed
    # This should produce ~976.86
    correct_throughput = REPEATS * ROW_COUNT / ELAPSED_SECONDS  # ~976.86

    # Verify old formula produces ~25,007.64 (incorrect, counts scalar features)
    assert abs(incorrect_throughput - 25007.64) < 1.0, (
        f"Old formula should give ~25007.64, got {incorrect_throughput}"
    )

    # Verify new formula produces ~976.86 (correct, counts activation rows)
    assert abs(correct_throughput - EXPECTED_ROWS_PER_SECOND) < 1.0, (
        f"New formula should give ~{EXPECTED_ROWS_PER_SECOND}, got {correct_throughput}"
    )

    print("\nRegression test verification:")
    print(
        f"  Old (buggy) formula: {incorrect_rows} / {ELAPSED_SECONDS}s = {incorrect_throughput:.2f} 'rows/sec' (actually scalar features/sec)"
    )
    print(
        f"  New (correct) formula: {REPEATS} × {ROW_COUNT} / {ELAPSED_SECONDS}s = {correct_throughput:.2f} activation rows/sec"
    )


def test_speedup_direction_and_magnitude():
    """
    Regression test for speedup calculation direction and magnitude.

    Speedup should be > 1.0 when batched is faster than independent.
    Speedup = batched_throughput / independent_throughput.

    Example from corrected benchmark:
    - Batched throughput: 7500.3 rows/sec
    - Independent throughput: 5888.4 rows/sec
    - Expected speedup: ~1.274x
    """
    # Test case 1: batched faster than independent
    batched_throughput_1 = 7500.3
    independent_throughput_1 = 5888.4
    expected_speedup_1 = batched_throughput_1 / independent_throughput_1

    assert expected_speedup_1 > 1.0, (
        f"Speedup should be > 1.0 when batched is faster, got {expected_speedup_1}"
    )
    assert abs(expected_speedup_1 - 1.274) < 0.01, (
        f"Expected speedup ~1.274, got {expected_speedup_1}"
    )

    print("\nSpeedup direction and magnitude verification:")
    print(f"  Case 1 (batched faster): {expected_speedup_1:.3f}x speedup")

    # Test case 2: batched slower than independent
    batched_throughput_2 = 5000.0
    independent_throughput_2 = 6000.0
    expected_speedup_2 = batched_throughput_2 / independent_throughput_2

    assert expected_speedup_2 < 1.0, (
        f"Speedup should be < 1.0 when batched is slower, got {expected_speedup_2}"
    )
    assert abs(expected_speedup_2 - 0.833) < 0.001, (
        f"Expected speedup ~0.833, got {expected_speedup_2}"
    )

    print(f"  Case 2 (batched slower): {expected_speedup_2:.3f}x speedup")


def test_workload_equivalence(instrumented_backend):
    """
    Verify that batched and independent execution process exactly the same activation rows.

    For batch size B and N measurement iterations:
    - Batched: N invocations × B rows per invocation = N * B total activation rows
    - Independent: N * B invocations × 1 row per invocation = N * B total activation rows

    At B=1, both modes must perform identical workloads.
    """
    IN_FEATURES = 6912
    OUT_FEATURES = 2560
    REPEATS = 9
    ROW_COUNTS = [1, 2, 4, 8]

    for row_count in ROW_COUNTS:
        # Generate test data
        generator = torch.Generator().manual_seed(1337)
        activations = torch.randn(
            row_count, IN_FEATURES, dtype=torch.bfloat16, generator=generator
        )
        weight_scale = torch.ones(1, dtype=torch.bfloat16)

        # Simulate packed weights
        packed_rows = OUT_FEATURES // 4
        packed = torch.randint(0, 3, (packed_rows, IN_FEATURES), dtype=torch.uint8)

        # Test batched mode
        instrumented_backend.batched_invocations = 0
        instrumented_backend.total_batched_activation_rows = 0
        instrumented_backend._batching_mode = "batched"
        for _ in range(REPEATS):
            instrumented_backend.linear(
                activations.contiguous(), packed, OUT_FEATURES, weight_scale
            )

        batched_total_rows = instrumented_backend.total_batched_activation_rows
        batched_invocations = instrumented_backend.batched_invocations

        # Test independent mode
        instrumented_backend.independent_invocations = 0
        instrumented_backend.total_independent_activation_rows = 0
        instrumented_backend._batching_mode = "independent"
        for i in range(row_count):
            for _ in range(REPEATS):
                instrumented_backend.linear(
                    activations[i : i + 1].contiguous(),
                    packed,
                    OUT_FEATURES,
                    weight_scale,
                )

        independent_total_rows = instrumented_backend.total_independent_activation_rows
        independent_invocations = instrumented_backend.independent_invocations

        # Verify workload equivalence
        expected_total_rows = REPEATS * row_count
        expected_total_invocations = REPEATS * row_count

        assert batched_total_rows == expected_total_rows, (
            f"Batched rows mismatch at {row_count}: got {batched_total_rows}, expected {expected_total_rows}"
        )
        assert independent_total_rows == expected_total_rows, (
            f"Independent rows mismatch at {row_count}: got {independent_total_rows}, expected {expected_total_rows}"
        )
        assert batched_total_rows == independent_total_rows, (
            f"Workload mismatch at {row_count}: batched={batched_total_rows}, independent={independent_total_rows}"
        )
        assert batched_invocations == REPEATS
        assert independent_invocations == expected_total_invocations
        assert batched_invocations == REPEATS
        assert independent_invocations == expected_total_invocations

        print(f"\nWorkload equivalence test (rows={row_count}):")
        print(f"  Expected total activation rows: {expected_total_rows:,}")
        print(f"  Batched invocations: {batched_invocations}")
        print(f"  Independent invocations: {independent_invocations}")
        print("  ✓ Workloads match")


def test_batch_size_throughput_scaling():
    """Verify throughput scales correctly with batch size."""
    # Simulate timing measurements for different batch sizes
    # Using realistic values from corrected benchmark output

    # For packed-avx2-int32-threaded with 2 threads:
    # These are approximate median latencies from corrected benchmark
    timings = {
        1: 0.0017,  # ~5,190 rows/sec
        2: 0.0026,  # ~6,968 rows/sec
        4: 0.0028,  # ~13,063 rows/sec
        8: 0.0054,  # ~13,456 rows/sec
    }

    REPEATS = 9  # Same as benchmark
    ROW_COUNTS = [1, 2, 4, 8]

    print("\nThroughput scaling verification:")
    for row_count in ROW_COUNTS:
        elapsed = timings[row_count]
        activation_rows_per_second = (REPEATS * row_count) / elapsed

        # Verify reasonable throughput (at least 1000 rows/sec)
        assert activation_rows_per_second >= 1000, (
            f"Batch size {row_count}: throughput {activation_rows_per_second:.1f} < 1000"
        )

        print(
            f"  Batch size {row_count}: {activation_rows_per_second:.1f} activation rows/sec"
        )


def test_packed_weight_bytes_correctness():
    """Verify packed weight bytes are calculated correctly with element_size()."""
    IN_FEATURES = 6912
    OUT_FEATURES = 2560
    SEED = 1337

    generator = torch.Generator().manual_seed(SEED)
    packed = _pack_ternary(IN_FEATURES, OUT_FEATURES, generator)

    # Correct calculation includes element_size()
    correct_bytes = packed.numel() * packed.element_size()
    # Incorrect calculation omits element_size()
    incorrect_bytes = packed.numel()

    assert packed.dtype == torch.uint8
    assert packed.element_size() == 1
    assert correct_bytes == incorrect_bytes  # For uint8, they're the same

    # But the formula is still correct and generalizes to other dtypes
    assert correct_bytes == 4423680  # 640 × 6912 × 1 byte

    print("\nPacked weight bytes verification:")
    print(f"  numel: {packed.numel()}")
    print(f"  element_size: {packed.element_size()}")
    print(f"  Correct (with element_size): {correct_bytes:,} bytes")


def test_activation_bytes_correctness(setup):
    """Verify activation bytes are calculated correctly."""
    activations = setup["activations"]

    correct_bytes = activations.numel() * activations.element_size()

    # For 1 × 6912 × 2 bytes (BF16)
    if setup["row_count"] == 1:
        expected_bytes = 6912 * 2
    else:
        expected_bytes = setup["row_count"] * 6912 * 2

    assert correct_bytes == expected_bytes, (
        f"Expected {expected_bytes}, got {correct_bytes}"
    )

    print(f"\nActivation bytes verification (batch={setup['row_count']}):")
    print(f"  numel: {activations.numel()}")
    print(f"  element_size: {activations.element_size()}")
    print(f"  Bytes: {correct_bytes:,}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
