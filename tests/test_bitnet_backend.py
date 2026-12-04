import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from cpu_affinity import cpu_topology, native_worker_affinities

from bananamilkshakes.core.bitnet import (
    BitLinear,
    BitNetConfig,
    BitNetModel,
    _shared_activation_quantization_group,
    _shared_quantized_activations,
    quantize_activations,
    quantize_activations_fixed,
    quantize_activations_int8,
    unpack_ternary_weights,
    validate_packed_ternary_weights,
)
from bananamilkshakes.core.bitnet_backend import (
    _check_avx2,
    _check_avx512_vnni,
    _compiler_flags,
    backend_runtime_metadata,
    resolve_backend,
)
from bananamilkshakes.runtime.inference import InferenceSession


def _pack(ternary):
    rows = (ternary.shape[0] + 3) // 4
    packed = torch.zeros((rows, ternary.shape[1]), dtype=torch.uint8)
    for row in range(ternary.shape[0]):
        packed[row % rows] |= (ternary[row] + 1).to(torch.uint8) << (2 * (row // rows))
    return packed


def _reference(inputs, packed, outputs, scale):
    return (
        torch.nn.functional.linear(
            quantize_activations(inputs)[0], unpack_ternary_weights(packed)[:outputs]
        )
        * scale
    )


def _native_pair():
    try:
        scalar = resolve_backend("packed-scalar")
    except RuntimeError as error:
        pytest.skip(f"Optional C++ compiler unavailable: {error}")
    try:
        avx2 = resolve_backend("packed-avx2")
    except RuntimeError as error:
        if "requires an x86 CPU" not in str(error):
            raise
        avx2 = None
    return scalar, avx2


def _backends(scalar, avx2):
    return (scalar,) if avx2 is None else (scalar, avx2)


def _integer_accumulators(backend, activations, packed, outputs, workers=1):
    activations = activations.contiguous()
    packed = packed.contiguous()
    result = torch.empty((activations.shape[0], outputs), dtype=torch.int64)
    args = (
        ctypes.cast(activations.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(result.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        activations.shape[0],
        activations.shape[1],
        outputs,
    )
    if backend.shared:
        indices = (
            backend._preindexed_weights(packed, packed, activations.shape[1], outputs)
            if backend.preindexed
            else None
        )
        timers = [ctypes.c_int64() for _ in range(5)]
        workspace = ctypes.c_size_t()
        effective_workers = ctypes.c_size_t()
        status = backend._function(
            args[0],
            args[1],
            ctypes.cast(indices.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
            if indices is not None
            else None,
            args[2],
            *args[3:],
            workers,
            *(ctypes.byref(value) for value in timers),
            ctypes.byref(workspace),
            ctypes.byref(effective_workers),
        )
    elif backend.lut:
        timers = [ctypes.c_int64() for _ in range(5)]
        workspace = ctypes.c_size_t()
        effective_workers = ctypes.c_size_t()
        status = backend._function(
            *args,
            workers,
            *(ctypes.byref(value) for value in timers),
            ctypes.byref(workspace),
            ctypes.byref(effective_workers),
        )
    elif backend.tiled:
        validation = ctypes.c_int64()
        scheduling = ctypes.c_int64()
        effective_workers = ctypes.c_size_t()
        status = backend._function(
            *args,
            workers,
            ctypes.byref(validation),
            ctypes.byref(scheduling),
            ctypes.byref(effective_workers),
        )
    elif backend.int32:
        validation = ctypes.c_int64()
        eligibility = ctypes.c_int64()
        scheduling = ctypes.c_int64()
        effective_workers = ctypes.c_size_t()
        status = backend._function(
            *args,
            workers,
            ctypes.byref(validation),
            ctypes.byref(eligibility),
            ctypes.byref(scheduling),
            ctypes.byref(effective_workers),
        )
    else:
        status = backend._function(*args)
    assert status == 0
    return result


def _int32_eligibility_status(backend, activations, packed, outputs):
    activations = activations.contiguous()
    packed = packed.contiguous()
    result = torch.empty((activations.shape[0], outputs), dtype=torch.int64)
    validation = ctypes.c_int64()
    eligibility = ctypes.c_int64()
    scheduling = ctypes.c_int64()
    effective_workers = ctypes.c_size_t()
    status = backend._function(
        ctypes.cast(activations.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(result.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        activations.shape[0],
        activations.shape[1],
        outputs,
        1,
        ctypes.byref(validation),
        ctypes.byref(eligibility),
        ctypes.byref(scheduling),
        ctypes.byref(effective_workers),
    )
    return status, result


def _avx512_backend():
    try:
        return resolve_backend("packed-avx512")
    except RuntimeError as error:
        if "requires x86 AVX-512F" in str(error):
            pytest.skip(str(error))
        if "require GCC or Clang" in str(error):
            pytest.skip(str(error))
        raise


def test_activation_integer_quantization_boundaries_and_fixed_point():
    inputs = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]], dtype=torch.bfloat16)
    quantized, scale = quantize_activations_int8(inputs)
    assert quantized.tolist() == [[-127, -64, 0, 64, 127]]
    dequantized, _ = quantize_activations(inputs)
    fixed, exponent = quantize_activations_fixed(inputs)
    restored = torch.ldexp(fixed.float(), (exponent - 14)[:, None]).to(inputs.dtype)
    assert torch.equal(restored, dequantized)
    assert scale.item() == 127


def test_all_ternary_symbols_and_signed_activations_match_reference():
    scalar, avx2 = _native_pair()
    ternary = torch.tensor(
        [[-1, 0, 1, -1], [1, -1, 0, 1], [0, 1, -1, 0], [-1, 0, 1, -1]],
        dtype=torch.int8,
    )
    packed = _pack(ternary)
    inputs = torch.tensor(
        [[1.0, -1.0, 0.0, 0.5], [-0.25, 0.75, -1.0, 0.0]],
        dtype=torch.bfloat16,
    )
    scale = torch.tensor([1.25], dtype=torch.bfloat16)
    expected = _reference(inputs, packed, 4, scale)
    assert torch.equal(scalar.linear(inputs, packed, 4, scale), expected)
    if avx2 is not None:
        assert torch.equal(avx2.linear(inputs, packed, 4, scale), expected)


def test_native_non_aligned_dimensions_tails_and_multiple_tokens():
    scalar, avx2 = _native_pair()
    generator = torch.Generator().manual_seed(771)
    ternary = torch.randint(-1, 2, (7, 35), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    inputs = torch.randn((2, 3, 35), generator=generator, dtype=torch.bfloat16)
    scale = torch.tensor([0.75], dtype=torch.bfloat16)
    expected = _reference(inputs, packed, 7, scale)
    actual_scalar = scalar.linear(inputs, packed, 7, scale)
    assert torch.equal(actual_scalar, expected)
    if avx2 is not None:
        assert torch.equal(avx2.linear(inputs, packed, 7, scale), expected)


def test_native_real_projection_shape_and_int64_accumulator():
    scalar, avx2 = _native_pair()
    packed = torch.full((6912 // 4, 2560), 0xAA, dtype=torch.uint8)
    inputs = torch.full((1, 2560), 1.0, dtype=torch.bfloat16)
    backends = list(_backends(scalar, avx2))
    backends.extend(
        [resolve_backend("packed-lut-scalar"), resolve_backend("packed-lut-threaded")]
    )
    for backend in backends:
        output = backend.linear(
            inputs, packed, 6912, torch.ones(1, dtype=torch.bfloat16)
        )
        assert output.shape == (1, 6912)
        assert torch.equal(output, torch.full_like(output, 2560))


def test_native_accumulator_exceeds_int32_without_overflow():
    scalar, avx2 = _native_pair()
    width = 400_000
    packed = torch.full((1, width), 0xAA, dtype=torch.uint8)
    inputs = torch.ones((1, width), dtype=torch.bfloat16)
    for backend in _backends(scalar, avx2):
        output = backend.linear(inputs, packed, 4, torch.ones(1, dtype=torch.bfloat16))
        assert torch.equal(output, torch.full_like(output, width))


def test_tiled_and_threaded_avx2_match_untiled_for_thread_counts_and_tails():
    _, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    tiled = resolve_backend("packed-avx2-tiled")
    threaded = resolve_backend("packed-avx2-threaded")
    generator = torch.Generator().manual_seed(914)
    ternary = torch.randint(-1, 2, (35, 127), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    inputs = torch.randn((2, 127), generator=generator, dtype=torch.bfloat16)
    scale = torch.tensor([0.5], dtype=torch.bfloat16)
    expected = avx2.linear(inputs, packed, 35, scale)
    previous_threads = torch.get_num_threads()
    try:
        for count in (1, 2, 4, 8, 16):
            torch.set_num_threads(count)
            threaded.thread_count = count
            assert torch.equal(tiled.linear(inputs, packed, 35, scale), expected)
            profile = {
                "packed_validation_seconds": 0.0,
                "thread_scheduling_seconds": 0.0,
                "native_worker_count": 0,
            }
            actual = threaded.linear(inputs, packed, 35, scale, profile)
            assert torch.equal(actual, expected)
            assert profile["native_worker_count"] == min(count, 6)
            if count > 1 and (hasattr(os, "sched_getaffinity") or os.name == "nt"):
                worker_masks = native_worker_affinities(threaded.worker_thread_ids())
                expected_affinity = (
                    sorted(os.sched_getaffinity(0))
                    if hasattr(os, "sched_getaffinity")
                    else cpu_topology()["available_cpus"]
                )
                assert worker_masks and all(
                    mask == expected_affinity for mask in worker_masks.values()
                )
    finally:
        torch.set_num_threads(previous_threads)


def test_int32_avx2_exact_oracle_for_adversarial_shapes_and_thread_counts():
    scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    int32 = resolve_backend("packed-avx2-int32-threaded")
    reuse = resolve_backend("packed-avx2-int32-reuse-threaded")
    generator = torch.Generator().manual_seed(220322)

    # Real model projection shapes include both exact vector widths and tails.
    for input_width, output_width in (
        (2560, 640),
        (2560, 2560),
        (2560, 6912),
        (6912, 2560),
    ):
        ternary = torch.randint(
            -1, 2, (output_width, input_width), generator=generator, dtype=torch.int8
        )
        packed = _pack(ternary)
        q = torch.randint(
            -16384,
            16385,
            (2, input_width),
            generator=generator,
            dtype=torch.int32,
        )
        expected = _integer_accumulators(scalar, q, packed, output_width)
        for backend in (int32, reuse):
            for workers in (1, 2, 4, 6, 8):
                actual = _integer_accumulators(
                    backend, q, packed, output_width, workers=workers
                )
                assert torch.equal(actual, expected)

    # Full-boundary adversaries exercise all-positive/all-negative inputs,
    # ternary signs, output-row interleave, horizontal reduction and K tails.
    width = 6912
    positive = torch.full((2, width), 0xAA, dtype=torch.uint8)
    negative = torch.full((2, width), 0x00, dtype=torch.uint8)
    activations = torch.stack(
        (
            torch.full((width,), 16384, dtype=torch.int32),
            torch.full((width,), -16384, dtype=torch.int32),
            torch.tensor(
                [16384 if index % 2 == 0 else -16384 for index in range(width)],
                dtype=torch.int32,
            ),
            torch.zeros(width, dtype=torch.int32),
        )
    )
    for packed in (positive, negative):
        expected = _integer_accumulators(scalar, activations, packed, 8)
        for backend in (int32, reuse):
            for workers in (1, 2, 4, 6, 8):
                assert torch.equal(
                    _integer_accumulators(backend, activations, packed, 8, workers),
                    expected,
                )

    # Small odd K and output width cover SIMD tail columns and incomplete
    # four-output groups with 2 and 4 independent activation rows.
    for rows in (2, 4):
        ternary = torch.randint(-1, 2, (19, 73), generator=generator, dtype=torch.int8)
        packed = _pack(ternary)
        q = torch.randint(
            -16384, 16385, (rows, 73), generator=generator, dtype=torch.int32
        )
        expected = _integer_accumulators(scalar, q, packed, 19)
        for backend in (int32, reuse):
            for workers in (1, 2, 4, 6, 8):
                assert torch.equal(
                    _integer_accumulators(backend, q, packed, 19, workers), expected
                )


def test_int32_activation_reuse_remains_explicit_and_not_auto_selected():
    _scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    candidate = resolve_backend("packed-avx2-int32-reuse-threaded")
    automatic = resolve_backend("auto")

    assert candidate.name == "packed-avx2-int32-reuse-threaded"
    assert candidate.threaded and candidate.int32
    assert automatic is None or automatic.name != candidate.name


def test_int32_avx2_boundary_eligibility_and_int64_fallback(monkeypatch):
    scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    int32 = resolve_backend("packed-avx2-int32-threaded")

    # The largest K whose all-positive quantizer-bound dot fits signed int32.
    accepted_width = (2**31 - 1) // 16384
    accepted_q = torch.full((1, accepted_width), 16384, dtype=torch.int32)
    accepted_weights = torch.full((1, accepted_width), 0xAA, dtype=torch.uint8)
    assert torch.equal(
        _integer_accumulators(int32, accepted_q, accepted_weights, 4),
        _integer_accumulators(scalar, accepted_q, accepted_weights, 4),
    )

    # One extra K coordinate is outside the proven signed-int32 dot domain.
    width = accepted_width + 1
    q = torch.full((1, width), 16384, dtype=torch.int32)
    packed = torch.full((1, width), 0xAA, dtype=torch.uint8)
    backend = resolve_backend("packed-avx2-int32-threaded")
    reuse_backend = resolve_backend("packed-avx2-int32-reuse-threaded")
    status, _partial = _int32_eligibility_status(backend, q, packed, 4)
    assert status == 2
    expected = _integer_accumulators(scalar, q, packed, 4)
    assert torch.equal(
        _integer_accumulators(resolve_backend("packed-avx2-threaded"), q, packed, 4),
        expected,
    )

    # Exercise the actual PyTorch backend fallback by substituting a test
    # quantizer result just beyond its current bound. No production clamp or
    # requantization is allowed; the existing int64 AVX2 implementation wins.
    import bananamilkshakes.core.bitnet as bitnet_module

    fallback_width = 7
    fallback_input = torch.zeros((1, fallback_width), dtype=torch.bfloat16)
    fallback_q = torch.full((1, fallback_width), 16385, dtype=torch.int32)
    fallback_packed = torch.full((1, fallback_width), 0xAA, dtype=torch.uint8)

    def outside_quantizer(_inputs, profile_timings=None):
        return fallback_q, torch.tensor([14], dtype=torch.int32)

    monkeypatch.setattr(bitnet_module, "quantize_activations_fixed", outside_quantizer)
    for candidate in (backend, reuse_backend):
        profile = {
            "packed_validation_seconds": 0.0,
            "thread_scheduling_seconds": 0.0,
        }
        actual = candidate.linear(
            fallback_input,
            fallback_packed,
            4,
            torch.ones(1, dtype=torch.bfloat16),
            profile,
        )
        expected = avx2.linear(
            fallback_input,
            fallback_packed,
            4,
            torch.ones(1, dtype=torch.bfloat16),
        )
        assert torch.equal(actual, expected)
        assert profile["int32_eligibility_fallbacks"] == 1

    # Also exercise fallback on the exact signed-INT32 dot boundary: the
    # maximum fixed-point q is valid, but K=131072 makes K*|q| exceed INT32_MAX.
    fallback_width = accepted_width + 1
    fallback_input = torch.zeros((1, fallback_width), dtype=torch.bfloat16)
    fallback_q = torch.full((1, fallback_width), 16384, dtype=torch.int32)
    fallback_packed = torch.full((1, fallback_width), 0xAA, dtype=torch.uint8)
    for candidate in (backend, reuse_backend):
        profile = {
            "packed_validation_seconds": 0.0,
            "thread_scheduling_seconds": 0.0,
        }
        actual = candidate.linear(
            fallback_input,
            fallback_packed,
            4,
            torch.ones(1, dtype=torch.bfloat16),
            profile,
        )
        expected = avx2.linear(
            fallback_input,
            fallback_packed,
            4,
            torch.ones(1, dtype=torch.bfloat16),
        )
        assert torch.equal(actual, expected)
        assert profile["int32_eligibility_fallbacks"] == 1
    assert profile["int32_eligibility_fallbacks"] == 1
    assert profile["packed_weight_validation_bytes_scanned"] == 2 * fallback_width
    assert backend_runtime_metadata(backend.name, backend)["int32_fallback_count"] == 2
    assert (
        backend_runtime_metadata(reuse_backend.name, reuse_backend)[
            "int32_fallback_count"
        ]
        == 2
    )


def test_int32_backend_rejects_reserved_symbols_before_compute():
    _scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    backend = resolve_backend("packed-avx2-int32")
    packed = torch.zeros((1, 9), dtype=torch.uint8)
    packed[0, 8] |= 3 << 6
    with pytest.raises(ValueError, match="invalid ternary"):
        backend.linear(
            torch.ones((2, 9), dtype=torch.bfloat16),
            packed,
            4,
            torch.ones(1, dtype=torch.bfloat16),
        )


def test_scoped_activation_quantization_reuses_exact_pair_and_invalidates_mutations():
    class PrequantizedBackend:
        supports_shared_activation_quantization = True

        def _linear_prequantized(self, *_args, **_kwargs):
            raise AssertionError("The context-only fixture must not dispatch")

    modules = (BitLinear(8, 8), BitLinear(8, 12))
    for module in modules:
        module.execution_backend = PrequantizedBackend()
        module.shared_activation_quantization = True
    inputs = torch.tensor(
        [[0.25, 0.5, 1.0, -1.0, 0.125, -0.5, 0.75, -0.25]],
        dtype=torch.bfloat16,
    )
    other = inputs.clone()
    profile = {}

    with _shared_activation_quantization_group(inputs, modules):
        first = _shared_quantized_activations(inputs, profile)
        repeated = _shared_quantized_activations(inputs, profile)
        assert first is not None
        assert repeated[0] is first[0]
        assert repeated[1] is first[1]
        assert _shared_quantized_activations(other, profile) is None

        inputs[0, 0] = 4.0
        mutated = _shared_quantized_activations(inputs, profile)
        assert mutated[0] is not first[0]
        assert not torch.equal(mutated[0], first[0])

    assert _shared_quantized_activations(inputs, profile) is None
    assert profile["activation_quantization_calls"] == 2
    assert profile["activation_quantization_reuse_hits"] == 1

    with _shared_activation_quantization_group(inputs, modules):
        fresh_forward = _shared_quantized_activations(inputs, profile)
        assert fresh_forward[0] is not mutated[0]
    assert profile["activation_quantization_calls"] == 3


def test_shared_activation_reuse_preserves_int64_fallback_and_validation(monkeypatch):
    import bananamilkshakes.core.bitnet as bitnet_module

    backend = resolve_backend("packed-avx2-int32-threaded")
    backend.thread_count = 2
    from scripts import benchmark_bitnet

    profile = benchmark_bitnet._profile_template()
    fallback_before = backend.int32_fallback_count
    projections = (BitLinear(7, 4), BitLinear(7, 4))
    for module in projections:
        module.weight.fill_(0xAA)
        module.weight_scale.fill_(1)
        module.execution_backend = backend
        module.shared_activation_quantization = True
        module.profile_timings = profile
    inputs = torch.zeros((1, 7), dtype=torch.bfloat16)
    fixed = torch.full((1, 7), 16385, dtype=torch.int32)

    def outside_quantizer(_inputs, profile_timings=None):
        if profile_timings is not None:
            profile_timings["activation_quantization_calls"] = (
                profile_timings.get("activation_quantization_calls", 0) + 1
            )
        return fixed, torch.tensor([14], dtype=torch.int32)

    monkeypatch.setattr(bitnet_module, "quantize_activations_fixed", outside_quantizer)
    with _shared_activation_quantization_group(inputs, projections):
        actual = tuple(module(inputs) for module in projections)

    scalar = resolve_backend("packed-avx2-threaded")
    expected = tuple(
        scalar.linear(inputs, module.weight, module.out_features, module.weight_scale)
        for module in projections
    )
    assert all(
        torch.equal(left, right) for left, right in zip(actual, expected, strict=True)
    )
    assert profile["activation_quantization_calls"] == 1
    assert profile["activation_quantization_reuse_hits"] == 1
    assert profile["int32_eligibility_fallbacks"] == 2
    assert backend.int32_fallback_count - fallback_before == 2
    assert (
        profile["packed_weight_validation_bytes_scanned"]
        == 4 * projections[0].weight.numel()
    )


def test_int32_unprofiled_dispatch_preserves_effective_worker_observation():
    _scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    backend = resolve_backend("packed-avx2-int32-threaded")
    backend.thread_count = 4
    inputs = torch.randn(
        (8, 256), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(782)
    )
    packed = torch.full((32, 256), 0xAA, dtype=torch.uint8)
    backend.linear(inputs, packed, 128, torch.ones(1, dtype=torch.bfloat16))
    assert backend.effective_worker_count == 4
    assert (
        backend_runtime_metadata(backend.name, backend)[
            "effective_worker_count_last_dispatch"
        ]
        == 4
    )


def test_int32_profile_separates_eligibility_scan_and_counts_validation_bytes():
    _scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    backend = resolve_backend("packed-avx2-int32-threaded")
    backend.thread_count = 2
    inputs = torch.randn(
        (2, 67), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(783)
    )
    packed = torch.full((8, 67), 0xAA, dtype=torch.uint8)
    profile = {
        "packed_validation_seconds": 0.0,
        "thread_scheduling_seconds": 0.0,
        "packed_weight_validation_bytes_scanned": 0,
    }
    backend.linear(inputs, packed, 32, torch.ones(1, dtype=torch.bfloat16), profile)
    assert profile["int32_eligibility_scan_seconds"] > 0
    assert profile["packed_weight_validation_bytes_scanned"] == packed.numel()
    assert profile.get("int32_eligibility_fallbacks", 0) == 0


def test_int32_profile_fingerprint_is_explicit_and_not_an_automatic_candidate():
    from pathlib import Path

    from run_bitnet import _hardware_profile_jobs

    root = Path(__file__).resolve().parents[1]
    hardware = {
        "cpu": {"runtime_isa": ["avx2"]},
        "cpu_environment_fingerprint": "synthetic-cpu-environment",
    }
    automatic = _hardware_profile_jobs(root, hardware, [0, 1, 2, 3])
    assert all("int32" not in job["key"] for job in automatic)

    explicit = _hardware_profile_jobs(
        root,
        hardware,
        [0, 1, 2, 3],
        explicit=("packed-avx2-int32-threaded",),
    )
    assert len(explicit) == 1
    assert explicit[0]["key"].startswith("bitnet:packed-avx2-int32-threaded:")
    assert explicit[0]["dependencies"]["kernel_fingerprint"]
    command = explicit[0]["command"](1.0)
    assert command[command.index("--backend") + 1] == "packed-avx2-int32-threaded"


def test_int32_full_model_logits_cache_and_greedy_generation_match_int64():
    _scalar, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(220223)
    config = BitNetConfig(
        vocab_size=23,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=12,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
    )
    int64_model = BitNetModel(config)
    generator = torch.Generator().manual_seed(220224)
    for module in int64_model.modules():
        if isinstance(module, BitLinear):
            ternary = torch.randint(
                -1,
                2,
                (module.out_features, module.in_features),
                generator=generator,
                dtype=torch.int8,
            )
            module.weight.copy_(_pack(ternary))
            module.weight_scale.fill_(0.75)
    int32_model = BitNetModel(config)
    int32_model.load_state_dict(int64_model.state_dict(), strict=True)
    torch.random.set_rng_state(rng_state)
    from scripts import benchmark_bitnet

    int64_profile = benchmark_bitnet._profile_template()
    profile = benchmark_bitnet._profile_template()
    for module in int64_model.modules():
        if hasattr(module, "profile_timings"):
            module.profile_timings = int64_profile
    for module in int32_model.modules():
        if hasattr(module, "profile_timings"):
            module.profile_timings = profile
    tokens = torch.tensor([[1, 7, 2, 11], [2, 3, 4, 6]])

    for workers in (1, 2, 4, 6, 8):
        int64_model.set_execution_backend("packed-avx2-threaded", threads=workers)
        int32_model.set_execution_backend("packed-avx2-int32-threaded", threads=workers)
        int32_model.set_shared_activation_quantization(True)
        int64_profile.update(benchmark_bitnet._profile_template())
        profile.update(benchmark_bitnet._profile_template())
        with torch.inference_mode():
            logits64, cache64 = int64_model.forward_with_kv(tokens)
            logits32, cache32 = int32_model.forward_with_kv(tokens)
        assert torch.equal(logits32, logits64)
        assert int64_profile["activation_quantization_calls"] == 14
        assert int64_profile["activation_quantization_reuse_hits"] == 0
        assert all(
            torch.equal(left, right)
            for layer64, layer32 in zip(cache64, cache32, strict=True)
            for left, right in zip(layer64, layer32, strict=True)
        )
        assert profile["activation_quantization_calls"] == 8
        assert profile["activation_quantization_reuse_hits"] == 6

    changed_tokens = torch.tensor([[3, 8, 1], [6, 2, 9]])
    with torch.inference_mode():
        changed64, _ = int64_model.forward_with_kv(changed_tokens)
        changed32, _ = int32_model.forward_with_kv(changed_tokens)
    assert torch.equal(changed32, changed64)
    assert profile["activation_quantization_calls"] == 16
    assert profile["activation_quantization_reuse_hits"] == 12

    session64, session32 = InferenceSession(int64_model), InferenceSession(int32_model)
    try:
        generated64 = session64.generate(tokens, 3)
        generated32 = session32.generate(tokens, 3)
        assert torch.equal(generated32, generated64)
        assert session32.cached_length == session64.cached_length
    finally:
        session64.close()
        session32.close()


def test_worker_metadata_does_not_depend_on_profile_counters():
    _, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    backend = resolve_backend("packed-avx2-threaded")
    backend.thread_count = 2
    packed = torch.full((8, 16), 0xAA, dtype=torch.uint8)
    inputs = torch.ones((1, 16), dtype=torch.bfloat16)
    scale = torch.ones(1, dtype=torch.bfloat16)
    backend.linear(inputs, packed, 32, scale)
    unprofiled = backend_runtime_metadata(backend.name, backend)
    assert unprofiled["native_worker_count_configured"] == 2
    assert unprofiled["effective_worker_count_last_dispatch"] == 2
    profile = {"packed_validation_seconds": 0.0, "thread_scheduling_seconds": 0.0}
    backend.linear(inputs, packed, 32, scale, profile)
    profiled = backend_runtime_metadata(backend.name, backend)
    assert profiled == unprofiled


def test_threaded_backend_concurrent_calls_are_independent_and_deterministic():
    _, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    threaded = resolve_backend("packed-avx2-threaded")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    threaded.thread_count = 4
    try:
        generator = torch.Generator().manual_seed(1017)
        ternary = torch.randint(-1, 2, (64, 257), generator=generator, dtype=torch.int8)
        packed = _pack(ternary)
        inputs = [
            torch.randn((3, 257), generator=generator, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        scale = torch.tensor([1.0], dtype=torch.bfloat16)
        expected = [avx2.linear(item, packed, 64, scale) for item in inputs]
        with ThreadPoolExecutor(max_workers=2) as executor:
            actual = list(
                executor.map(
                    lambda item: threaded.linear(item, packed, 64, scale), inputs
                )
            )
        assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    finally:
        torch.set_num_threads(previous_threads)


def test_threaded_backend_keeps_concurrent_inference_sessions_isolated():
    _, avx2 = _native_pair()
    if avx2 is None:
        pytest.skip("AVX2 is unavailable")
    config = BitNetConfig(
        vocab_size=19,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=8,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    model = BitNetModel(config)
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.weight.zero_()
    model.set_execution_backend("packed-avx2-threaded", threads=2)
    model.set_shared_activation_quantization(True)
    sessions = [InferenceSession(model), InferenceSession(model)]
    prompts = [torch.tensor([[1, 2]]), torch.tensor([[3, 4, 5]])]
    with ThreadPoolExecutor(max_workers=2) as executor:
        logits = list(
            executor.map(lambda pair: pair[0].prefill(pair[1]), zip(sessions, prompts))
        )
    assert [session.cached_length for session in sessions] == [2, 3]
    assert all(
        output.shape[:2] == prompt.shape
        for output, prompt in zip(logits, prompts, strict=True)
    )
    assert sessions[0].state.cache_state.value == "ready"
    assert sessions[1].state.cache_state.value == "ready"
    assert 1 <= model.effective_native_worker_count <= 2
    for session in sessions:
        session.close()


def test_packed_symbol_validation_checks_full_tensor_and_mutations_fail():
    scalar, avx2 = _native_pair()
    packed = torch.zeros((2, 35), dtype=torch.uint8)
    validate_packed_ternary_weights(packed)
    packed[1, 34] |= 3 << 6
    with pytest.raises(ValueError, match="non-ternary"):
        validate_packed_ternary_weights(packed)
    inputs = torch.ones((1, 35), dtype=torch.bfloat16)
    backends = [scalar]
    if avx2 is not None:
        backends.extend(
            [
                resolve_backend("packed-avx2-tiled"),
                resolve_backend("packed-avx2-threaded"),
                resolve_backend("packed-avx2-int32"),
                resolve_backend("packed-avx2-int32-threaded"),
                resolve_backend("packed-avx2-int32-reuse"),
                resolve_backend("packed-avx2-int32-reuse-threaded"),
            ]
        )
    try:
        backends.extend(
            [
                resolve_backend("packed-avx512"),
                resolve_backend("packed-avx512-threaded"),
            ]
        )
    except RuntimeError as error:
        if "requires x86 AVX-512F" not in str(error):
            raise
    for backend in backends:
        with pytest.raises(ValueError, match="invalid ternary"):
            backend.linear(inputs, packed, 8, torch.ones(1, dtype=torch.bfloat16))
    for backend in (
        resolve_backend("packed-lut-scalar"),
        resolve_backend("packed-lut-threaded"),
        resolve_backend("packed-lut-shared"),
        resolve_backend("packed-lut-shared-threaded"),
        resolve_backend("packed-lut-preindexed"),
        resolve_backend("packed-lut-preindexed-threaded"),
    ):
        with pytest.raises(ValueError, match="invalid ternary"):
            backend.linear(inputs, packed, 8, torch.ones(1, dtype=torch.bfloat16))


def test_lut_group_three_matches_all_27_ternary_combinations_exactly():
    scalar, _ = _native_pair()
    lut = resolve_backend("packed-lut-scalar")
    ternary = torch.empty((27, 3), dtype=torch.int8)
    for combination in range(27):
        value = combination
        for lane in range(3):
            ternary[combination, lane] = value % 3 - 1
            value //= 3
    packed = _pack(ternary)
    activations = torch.tensor([[17, -9, 5], [-32768, 32767, 0]], dtype=torch.int32)
    assert torch.equal(
        _integer_accumulators(lut, activations, packed, 27),
        _integer_accumulators(scalar, activations, packed, 27),
    )


def test_lut_random_tails_threads_profile_and_exact_accumulation():
    scalar, _ = _native_pair()
    generator = torch.Generator().manual_seed(19019)
    ternary = torch.randint(-1, 2, (35, 67), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    q = torch.randint(-32000, 32000, (3, 67), generator=generator, dtype=torch.int32)
    q[0, :5] = torch.tensor([-32768, 32767, -1, 0, 1], dtype=torch.int32)
    expected = _integer_accumulators(scalar, q, packed, 35)
    threaded = resolve_backend("packed-lut-threaded")
    for workers in (1, 2, 4, 8):
        assert torch.equal(
            _integer_accumulators(threaded, q, packed, 35, workers), expected
        )
    profile = {
        key: 0.0
        for key in (
            "activation_quantization_seconds",
            "output_rescaling_seconds",
            "packed_validation_seconds",
            "thread_scheduling_seconds",
            "lut_construction_seconds",
            "packed_weight_index_decoding_seconds",
            "lut_lookup_accumulation_seconds",
            "lut_workspace_bytes_peak",
            "native_worker_count",
            "lut_table_entries",
            "lut_group_size",
            "lut_output_tile_rows",
        )
    }
    threaded.thread_count = 4
    threaded.linear(
        torch.randn((2, 67), generator=generator, dtype=torch.bfloat16),
        packed,
        35,
        torch.ones(1, dtype=torch.bfloat16),
        profile,
    )
    assert profile["lut_construction_seconds"] > 0
    assert profile["packed_weight_index_decoding_seconds"] > 0
    assert profile["lut_lookup_accumulation_seconds"] > 0
    assert profile["lut_table_entries"] == 27
    assert profile["lut_group_size"] == 3
    assert profile["lut_output_tile_rows"] == 16
    assert profile["lut_workspace_bytes_peak"] == 4 * 27 * 8


def test_lut_int64_accumulation_exceeds_int32_without_overflow():
    scalar, _ = _native_pair()
    width = 400_000
    packed = torch.full((1, width), 0xAA, dtype=torch.uint8)
    q = torch.full((1, width), 32767, dtype=torch.int32)
    expected = _integer_accumulators(scalar, q, packed, 4)
    for name in (
        "packed-lut-scalar",
        "packed-lut-shared",
        "packed-lut-preindexed",
    ):
        assert torch.equal(
            _integer_accumulators(resolve_backend(name), q, packed, 4), expected
        )


def test_shared_and_preindexed_luts_match_scalar_for_all_symbols_and_tails():
    scalar, _ = _native_pair()
    generator = torch.Generator().manual_seed(19019)
    ternary = torch.tensor(
        [[((code // (3**lane)) % 3) - 1 for lane in range(3)] for code in range(27)],
        dtype=torch.int8,
    )
    ternary = torch.cat(
        (ternary, torch.randint(-1, 2, (27, 4), generator=generator, dtype=torch.int8)),
        dim=1,
    )
    packed = _pack(ternary)
    fixed = torch.tensor(
        [[-32768, 0, 32767, 7, -11, 0, 0], [127, -128, 0, 9, 3, -4, 1]],
        dtype=torch.int32,
    )
    expected = _integer_accumulators(scalar, fixed, packed, ternary.shape[0])
    inputs = fixed.to(dtype=torch.bfloat16)
    scale = torch.ones(1, dtype=torch.bfloat16)
    preindexed_backend = None
    for backend_name in (
        "packed-lut-shared",
        "packed-lut-shared-threaded",
        "packed-lut-preindexed",
        "packed-lut-preindexed-threaded",
    ):
        backend = resolve_backend(backend_name)
        for workers in (1, 2, 4, 8):
            backend.thread_count = workers
            assert torch.equal(
                _integer_accumulators(
                    backend, fixed, packed, ternary.shape[0], workers
                ),
                expected,
            ), (backend_name, workers)
        if backend.preindexed:
            preindexed_backend = backend
    assert preindexed_backend is not None
    actual = preindexed_backend.linear(inputs, packed, ternary.shape[0], scale)
    assert preindexed_backend._preindex_cache[id(packed)][2].numel() == (
        ternary.shape[0] * ((ternary.shape[1] + 2) // 3)
    )
    profile = {
        key: 0
        for key in (
            "packed_validation_seconds",
            "shared_lut_construction_seconds",
            "shared_lut_lookup_accumulation_worker_seconds",
            "shared_lut_output_write_worker_seconds",
            "thread_scheduling_seconds",
        )
    }
    preindexed_backend.linear(
        inputs, packed, ternary.shape[0], scale, profile_timings=profile
    )
    assert profile["packed_weight_logical_validation_bytes"] == (
        packed.numel() + ternary.shape[0] * ternary.shape[1]
    )
    assert profile["derived_index_logical_bytes_read"] == (
        ternary.shape[0] * ((ternary.shape[1] + 2) // 3) * (inputs.shape[0] + 1)
    )
    first_symbol = int(packed[0, 0]) & 3
    packed[0, 0] = (int(packed[0, 0]) & 0xFC) | ((first_symbol + 1) % 3)
    replacement = preindexed_backend.linear(inputs, packed, ternary.shape[0], scale)
    updated_reference = scalar.linear(inputs, packed, ternary.shape[0], scale)
    assert not torch.equal(actual, replacement)
    assert torch.equal(replacement, updated_reference)
    first_symbol = int(packed[0, 0]) & 3
    packed.data[0, 0] = (int(packed[0, 0]) & 0xFC) | ((first_symbol + 1) % 3)
    mutated = preindexed_backend.linear(inputs, packed, ternary.shape[0], scale)
    mutated_reference = scalar.linear(inputs, packed, ternary.shape[0], scale)
    assert torch.equal(mutated, mutated_reference)
    replacement_packed = packed.clone()
    replacement_output = preindexed_backend.linear(
        inputs, replacement_packed, ternary.shape[0], scale
    )
    assert torch.equal(
        replacement_output,
        scalar.linear(inputs, replacement_packed, ternary.shape[0], scale),
    )


def test_shared_lut_workspace_rebuilds_for_each_activation_and_is_thread_safe():
    scalar, _ = _native_pair()
    backend = resolve_backend("packed-lut-shared-threaded")
    backend.thread_count = 2
    generator = torch.Generator().manual_seed(19020)
    ternary = torch.randint(-1, 2, (64, 35), generator=generator, dtype=torch.int8)
    packed = _pack(ternary)
    scale = torch.ones(1, dtype=torch.bfloat16)
    batches = [
        torch.randn((4, 35), generator=generator, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(
            executor.map(
                lambda inputs: backend.linear(inputs, packed, 64, scale), batches
            )
        )
    for inputs, output in zip(batches, outputs, strict=True):
        assert torch.equal(output, scalar.linear(inputs, packed, 64, scale))


def test_unsupported_avx2_is_reported_and_reference_needs_no_compiler():
    with pytest.raises(RuntimeError, match="requires an x86 CPU"):
        _check_avx2(False)
    assert resolve_backend("reference") is None


def test_avx512_vnni_integer_accumulators_exact_with_tails_and_extrema():
    scalar, _ = _native_pair()
    vnni = _avx512_backend()
    generator = torch.Generator().manual_seed(18018)
    for outputs, width in ((7, 67), (35, 129)):
        q = torch.randint(
            -16384, 16384, (3, width), generator=generator, dtype=torch.int32
        )
        q[0, :6] = torch.tensor([-32768, 32767, -1, 0, 1, 16384], dtype=torch.int32)
        matrices = [
            torch.randint(
                -1, 2, (outputs, width), generator=generator, dtype=torch.int8
            ),
            torch.zeros((outputs, width), dtype=torch.int8),
            torch.ones((outputs, width), dtype=torch.int8),
            -torch.ones((outputs, width), dtype=torch.int8),
        ]
        for ternary in matrices:
            packed = _pack(ternary)
            expected = _integer_accumulators(scalar, q, packed, outputs)
            actual = _integer_accumulators(vnni, q, packed, outputs)
            assert torch.equal(actual, expected)


def test_avx512_vnni_all_ternary_signs_and_int32_fallback():
    scalar, _ = _native_pair()
    vnni = _avx512_backend()
    symbols = torch.tensor(
        [[-1, 0, 1] * 23, [1, -1, 0] * 23, [0, 1, -1] * 23, [-1, 1, 0] * 23],
        dtype=torch.int8,
    )
    packed = _pack(symbols)
    q = torch.full(
        (2, symbols.shape[1]), torch.iinfo(torch.int32).max, dtype=torch.int32
    )
    q[1] = torch.iinfo(torch.int32).min
    assert torch.equal(
        _integer_accumulators(vnni, q, packed, 4),
        _integer_accumulators(scalar, q, packed, 4),
    )


def test_avx512_vnni_64bit_reduction_avoids_intermediate_overflow():
    scalar, _ = _native_pair()
    vnni = _avx512_backend()
    width = 400_000
    packed = torch.full((1, width), 0xAA, dtype=torch.uint8)
    q = torch.full((1, width), 32767, dtype=torch.int32)
    actual = _integer_accumulators(vnni, q, packed, 4)
    expected = _integer_accumulators(scalar, q, packed, 4)
    assert torch.equal(actual, expected)
    assert actual[0, 0].item() == width * 32767


def test_avx512_vnni_tiled_threaded_matches_reference_projection_shape():
    _, _ = _native_pair()
    vnni = _avx512_backend()
    threaded = resolve_backend("packed-avx512-threaded")
    packed = torch.full((6912 // 4, 2560), 0xAA, dtype=torch.uint8)
    inputs = torch.ones((1, 2560), dtype=torch.bfloat16)
    expected = vnni.linear(inputs, packed, 6912, torch.ones(1, dtype=torch.bfloat16))
    for count in (1, 2, 4, 8):
        threaded.thread_count = count
        actual = threaded.linear(
            inputs, packed, 6912, torch.ones(1, dtype=torch.bfloat16)
        )
        assert torch.equal(actual, expected)
        assert threaded.effective_worker_count == count


def test_unsupported_avx512_vnni_request_is_informative():
    with pytest.raises(RuntimeError, match="AVX-512F and AVX-512 VNNI"):
        _check_avx512_vnni(False)


def test_avx512_vnni_compile_flags_are_explicit():
    flags = _compiler_flags("avx512_vnni")
    if os.name == "nt":
        assert "/arch:AVX512" in flags
    else:
        assert {"-mavx512f", "-mavx512vnni"}.issubset(flags)


def test_bitlinear_backend_switch_matches_reference():
    scalar, avx2 = _native_pair()
    layer = BitLinear(35, 8)
    torch.manual_seed(99)
    layer.weight.copy_(_pack(torch.randint(-1, 2, (8, 35), dtype=torch.int8)))
    inputs = torch.randn((3, 35), dtype=torch.bfloat16)
    expected = layer(inputs)
    for backend in _backends(scalar, avx2):
        layer.execution_backend = backend
        assert torch.equal(layer(inputs), expected)


def test_native_full_model_prefill_decode_and_greedy_match_reference():
    scalar, avx2 = _native_pair()
    backends = list(_backends(scalar, avx2))
    try:
        backends.extend(
            (
                resolve_backend("packed-avx512"),
                resolve_backend("packed-avx512-threaded"),
            )
        )
    except RuntimeError as error:
        if "requires x86 AVX-512F" not in str(error):
            raise
    backends.extend(
        [resolve_backend("packed-lut-scalar"), resolve_backend("packed-lut-threaded")]
    )
    config = BitNetConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=7,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    model = BitNetModel(config)
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.weight.zero_()
            module.weight_scale.fill_(0.75)
    tokens = torch.tensor([[1, 4, 2]])
    reference = InferenceSession(model)
    expected = reference.generate(tokens, 2)
    for backend in backends:
        model.set_execution_backend(backend.name, threads=2)
        session = InferenceSession(model)
        full = session.forward(tokens)
        cached = [session.prefill(tokens[:, :2])]
        for index in range(2, tokens.size(1)):
            cached.append(session.decode(tokens[:, index : index + 1]))
        torch.testing.assert_close(torch.cat(cached, dim=1), full, atol=0.03, rtol=0.03)
        actual = session.generate(tokens, 2)
        assert torch.equal(actual, expected)
        session.close()
    model.set_execution_backend("reference")
    reference.close()
