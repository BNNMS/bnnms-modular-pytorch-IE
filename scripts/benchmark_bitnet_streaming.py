"""Bounded full-model BitNet packed-projection streaming diagnostics.

This benchmark times projection replay only. Attention, normalization, residuals,
embeddings, KV-cache and sampling are excluded from replay measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from resumable_cases import _atomic_write

DEFAULT_MODEL = ROOT / ".cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127"
ROWS = (1, 8, 32, 128)
THREADS = (1, 4, 6, 8)
SCOPES = ("single_projection", "layer_projection_set", "full_model")
PROFILE_KEYS = (
    "packed_kernel_seconds",
    "packed_backend_linear_wall_seconds",
    "python_backend_dispatch_overhead_seconds",
    "python_input_validation_seconds",
    "activation_quantization_seconds",
    "activation_conversion_preparation_seconds",
    "activation_contiguous_preparation_seconds",
    "packed_weight_contiguous_seconds",
    "output_allocation_seconds",
    "native_abi_argument_preparation_seconds",
    "native_call_wall_seconds",
    "packed_validation_seconds",
    "int32_eligibility_scan_seconds",
    "int32_eligibility_fallbacks",
    "thread_scheduling_seconds",
    "output_rescaling_seconds",
    "activation_input_bytes",
    "activation_quantized_bytes",
    "packed_weight_contiguous_copy_bytes",
    "packed_weight_validation_bytes_scanned",
    "output_allocation_bytes",
    "native_worker_count",
    "attention_seconds",
    "feed_forward_seconds",
    "kv_cache_concat_seconds",
)


def projection_descriptors(config):
    """Derive the source model's registered BitLinear order from its config."""
    head_width = config.hidden_size // config.num_attention_heads
    specs = []
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}"
        specs.extend(
            (
                (f"{prefix}.self_attn.q_proj", config.hidden_size, config.hidden_size),
                (
                    f"{prefix}.self_attn.k_proj",
                    config.hidden_size,
                    config.num_key_value_heads * head_width,
                ),
                (
                    f"{prefix}.self_attn.v_proj",
                    config.hidden_size,
                    config.num_key_value_heads * head_width,
                ),
                (f"{prefix}.self_attn.o_proj", config.hidden_size, config.hidden_size),
                (
                    f"{prefix}.mlp.gate_proj",
                    config.hidden_size,
                    config.intermediate_size,
                ),
                (
                    f"{prefix}.mlp.up_proj",
                    config.hidden_size,
                    config.intermediate_size,
                ),
                (
                    f"{prefix}.mlp.down_proj",
                    config.intermediate_size,
                    config.hidden_size,
                ),
            )
        )
    return [
        {
            "name": name,
            "in_features": in_features,
            "out_features": out_features,
            "packed_weight_bytes": (out_features // 4) * in_features,
        }
        for name, in_features, out_features in specs
    ]


def scope_indices(scope, count):
    if scope == "single_projection":
        return range(1)
    if scope == "layer_projection_set":
        return range(min(7, count))
    if scope == "full_model":
        return range(count)
    raise ValueError(f"Unsupported projection scope: {scope}")


def _mad(values):
    if len(values) < 2:
        return None
    median = statistics.median(values)
    return statistics.median(abs(value - median) for value in values)


def _profile():
    return dict.fromkeys(PROFILE_KEYS, 0.0)


def _peak_rss_bytes():
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _cache_topology():
    root = Path("/sys/devices/system/cpu/cpu0/cache")
    caches = []
    for index in sorted(root.glob("index*")):
        try:
            item = {
                key: (index / filename).read_text(encoding="utf-8").strip()
                for key, filename in (
                    ("level", "level"),
                    ("type", "type"),
                    ("size", "size"),
                    ("line_size", "coherency_line_size"),
                    ("shared_cpu_list", "shared_cpu_list"),
                )
            }
        except OSError:
            continue
        caches.append(item)
    return caches


def _source_fingerprints():
    paths = (
        Path(__file__),
        ROOT / "src/bananamilkshakes/core/bitnet.py",
        ROOT / "src/bananamilkshakes/core/bitnet_backend.py",
        ROOT / "native/bitnet_packed_avx2_tiled.cpp",
        ROOT / "native/bitnet_packed_avx2_int32.cpp",
        ROOT / "native/bitnet_thread_pool.hpp",
    )
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def _synthetic_modules(specs, seed):
    from bananamilkshakes.core.bitnet import BitLinear

    generator = torch.Generator(device="cpu").manual_seed(seed)
    modules = []
    for spec in specs:
        module = BitLinear(spec["in_features"], spec["out_features"])
        packed = module.weight
        packed.zero_()
        for group in range(4):
            codes = torch.randint(
                0,
                3,
                packed.shape,
                dtype=torch.uint8,
                generator=generator,
            )
            packed.bitwise_or_(codes << (2 * group))
            del codes
        module.weight_scale.fill_(1)
        modules.append(module)
    activation_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    activations = [
        torch.randn(
            128,
            spec["in_features"],
            dtype=torch.bfloat16,
            generator=activation_generator,
        )
        for spec in specs
    ]
    return modules, activations


def _load_real_activations(model_path, capture_rows, specs):
    from bananamilkshakes.core.bitnet import BitLinear, load_bitnet

    load_timings = {}
    model = load_bitnet(
        model_path,
        device="cpu",
        backend="packed-avx2-threaded",
        native_threads=4,
        timings=load_timings,
    )
    modules = []
    names = []
    for layer in range(model.config.num_hidden_layers):
        block = model.layers[layer]
        modules.extend(
            (
                block.self_attn.q_proj,
                block.self_attn.k_proj,
                block.self_attn.v_proj,
                block.self_attn.o_proj,
                block.mlp.gate_proj,
                block.mlp.up_proj,
                block.mlp.down_proj,
            )
        )
        names.extend(spec["name"] for spec in specs[layer * 7 : layer * 7 + 7])
    if any(not isinstance(module, BitLinear) for module in modules):
        raise RuntimeError("Architecture projection order no longer matches BitLinear")
    captured = {}
    handles = []
    for name, module in zip(names, modules, strict=True):

        def capture(_module, args, *, key=name):
            value = args[0].detach()
            captured[key] = value.reshape(-1, value.shape[-1]).clone()

        handles.append(module.register_forward_pre_hook(capture))
    profile = _profile()
    for module in model.modules():
        if hasattr(module, "profile_timings"):
            module.profile_timings = profile
    generator = torch.Generator(device="cpu").manual_seed(220221)
    tokens = torch.randint(
        0,
        model.config.vocab_size,
        (1, capture_rows),
        dtype=torch.long,
        generator=generator,
    )
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            model.forward_with_kv(tokens)
    finally:
        for handle in handles:
            handle.remove()
        for module in model.modules():
            if hasattr(module, "profile_timings"):
                module.profile_timings = None
    capture_seconds = time.perf_counter() - started
    if set(captured) != set(names):
        raise RuntimeError("Did not capture one activation tensor per projection")
    activations = [captured[name] for name in names]
    forward_attribution = {
        "status": "completed",
        "scope": "one instrumented complete model prefill forward, inclusive wall timers",
        "activation_capture_rows": capture_rows,
        "full_forward_wall_seconds": capture_seconds,
        "attention_including_input_norm_and_attention_ops_seconds": profile[
            "attention_seconds"
        ],
        "feed_forward_including_norm_swiglu_and_projection_ops_seconds": profile[
            "feed_forward_seconds"
        ],
        "kv_cache_concat_seconds": profile["kv_cache_concat_seconds"],
        "packed_projection_components_seconds": {
            key: profile[key]
            for key in PROFILE_KEYS
            if key
            not in {
                "attention_seconds",
                "feed_forward_seconds",
                "kv_cache_concat_seconds",
            }
        },
        "overlap_policy": "attention/feed-forward timers are inclusive block segments; packed-projection timers are nested inside them; do not sum these fields",
        "instrumentation_note": "single correctness/capture pass; its wall timing is not used in kernel replay or end-to-end comparison",
    }
    return modules, activations, capture_seconds, load_timings, forward_attribution


def _check_parity(specs, modules, activations, backend_name, workers):
    from hardware_profile_worker import integer_accumulators

    from bananamilkshakes.core.bitnet import quantize_activations_fixed
    from bananamilkshakes.core.bitnet_backend import resolve_backend

    _attach_backend(modules, backend_name, workers)
    scalar = resolve_backend("packed-scalar")
    checked = set()
    results = []
    for spec, module, activation in zip(specs, modules, activations, strict=True):
        shape = (spec["in_features"], spec["out_features"])
        if shape in checked:
            continue
        checked.add(shape)
        test_input = activation[:1]
        fixed, _exponent = quantize_activations_fixed(test_input)
        expected_accumulators = integer_accumulators(
            scalar, fixed, module.weight, module.out_features
        )
        actual_accumulators = integer_accumulators(
            module.execution_backend, fixed, module.weight, module.out_features
        )
        if not torch.equal(expected_accumulators, actual_accumulators):
            raise RuntimeError(
                f"Exact scalar INT64 accumulator parity failed for projection shape {shape}"
            )
        with torch.inference_mode():
            expected = scalar.linear(
                test_input, module.weight, module.out_features, module.weight_scale
            )
            actual = module(test_input)
        if not torch.equal(expected, actual):
            raise RuntimeError(
                f"Exact scalar parity failed for projection shape {shape}"
            )
        results.append(
            {
                "shape": {"input_features": shape[0], "output_features": shape[1]},
                "status": "exact_raw_integer_accumulator_and_rescaled_output_match_against_packed_scalar_int64_backend",
                "raw_integer_accumulator_parity": "bitwise exact before output scaling",
                "output_dtype": str(actual.dtype),
            }
        )
    return results


def _attach_backend(modules, backend_name, workers):
    from bananamilkshakes.core.bitnet_backend import resolve_backend

    backend = resolve_backend(backend_name)
    if backend is None:
        raise RuntimeError("Expected a native packed backend")
    backend.thread_count = workers
    for module in modules:
        module.execution_backend = backend
    return backend


def _sweep(indices, modules, activations, rows):
    output = None
    with torch.inference_mode():
        for index in indices:
            module = modules[index]
            output = module(activations[index][:rows])
    return output


def _run_case(case, specs, modules, activations, started_at, budget):
    scope = case["scope"]
    indices = list(scope_indices(scope, len(modules)))
    selected_bytes = sum(specs[index]["packed_weight_bytes"] for index in indices)
    backend = _attach_backend(modules, case["backend"], case["threads"])
    fallback_count_before = backend.int32_fallback_count
    warm_started = time.perf_counter()
    _sweep(indices, modules, activations, case["rows"])
    warmup_seconds = time.perf_counter() - warm_started

    wall_samples = []
    cpu_samples = []
    worker_samples = []
    for _ in range(case["repeats"]):
        if time.perf_counter() - started_at >= budget:
            break
        cpu_before = time.process_time()
        wall_before = time.perf_counter()
        _sweep(indices, modules, activations, case["rows"])
        wall = time.perf_counter() - wall_before
        cpu = time.process_time() - cpu_before
        wall_samples.append(wall)
        cpu_samples.append(cpu)
        worker_samples.append(backend.effective_worker_count)
    if not wall_samples:
        return None
    median_wall = statistics.median(wall_samples)
    return {
        "status": "completed" if len(wall_samples) == case["repeats"] else "partial",
        "scope": scope,
        "backend": case["backend"],
        "workload_phase_class": "decode-shaped"
        if case["rows"] == 1
        else "prefill-shaped",
        "projection_count": len(indices),
        "input_rows": case["rows"],
        "requested_native_workers": case["threads"],
        "effective_workers_observed_last_projection": worker_samples[-1],
        "effective_worker_counts_per_sweep": worker_samples,
        "int32_eligibility_fallbacks_during_case": (
            backend.int32_fallback_count - fallback_count_before
        ),
        "packed_weight_bytes_in_scope": selected_bytes,
        "unique_packed_weight_footprint_bytes": selected_bytes,
        "packed_weight_validation_read_request_bytes_per_sweep": selected_bytes,
        "packed_weight_kernel_read_request_bytes_estimate_per_sweep": selected_bytes
        * case["rows"],
        "packed_weight_kernel_read_request_rate_estimate_bytes_per_second": (
            selected_bytes * case["rows"] / median_wall
        ),
        "packed_weight_validation_plus_kernel_request_rate_estimate_bytes_per_second": (
            selected_bytes * (case["rows"] + 1) / median_wall
        ),
        "complete_model_packed_weight_bytes_allocated": sum(
            spec["packed_weight_bytes"] for spec in specs
        ),
        "warmup_sweep_seconds": warmup_seconds,
        "steady_state_sweep_seconds": {
            "samples": len(wall_samples),
            "median": median_wall,
            "mad": _mad(wall_samples),
            "values": wall_samples,
        },
        "unique_packed_weight_footprint_bytes_per_second": selected_bytes / median_wall,
        "process_cpu_seconds_per_sweep": {
            "median": statistics.median(cpu_samples),
            "mad": _mad(cpu_samples),
        },
        "process_cpu_utilization_percent_aggregate": (
            100 * statistics.median(cpu_samples) / median_wall
        ),
        "peak_resident_set_bytes_process_high_water": _peak_rss_bytes(),
        "weight_cache_state": "warm/reused after warmup; physical cold-cache state uncontrolled",
        "timing_scope": "projection replay wall time only; excludes all non-projection Transformer work",
    }


def _profile_probe(specs, modules, activations, threads, backend_name):
    indices = list(scope_indices("full_model", len(modules)))
    backend = _attach_backend(modules, backend_name, threads)
    unprofiled = []
    profiled = []
    component_sets = []
    for index in range(2):
        profile = _profile()
        for module in modules:
            module.profile_timings = profile
        calls = ("unprofiled", "profiled") if index == 0 else ("profiled", "unprofiled")
        outputs = {}
        for label in calls:
            if label == "unprofiled":
                for module in modules:
                    module.profile_timings = None
            else:
                for module in modules:
                    module.profile_timings = profile
            started = time.perf_counter()
            outputs[label] = _sweep(indices, modules, activations, 1)
            elapsed = time.perf_counter() - started
            (unprofiled if label == "unprofiled" else profiled).append(elapsed)
        if not torch.equal(outputs["unprofiled"], outputs["profiled"]):
            raise RuntimeError("Profiled and unprofiled replay outputs differ")
        component_sets.append(profile)
    for module in modules:
        module.profile_timings = None
    keys = (
        "packed_kernel_seconds",
        "packed_backend_linear_wall_seconds",
        "python_backend_dispatch_overhead_seconds",
        "python_input_validation_seconds",
        "activation_quantization_seconds",
        "activation_conversion_preparation_seconds",
        "activation_contiguous_preparation_seconds",
        "packed_weight_contiguous_seconds",
        "output_allocation_seconds",
        "native_abi_argument_preparation_seconds",
        "native_call_wall_seconds",
        "int32_eligibility_scan_seconds",
        "int32_eligibility_fallbacks",
        "thread_scheduling_seconds",
        "packed_validation_seconds",
        "output_rescaling_seconds",
        "activation_input_bytes",
        "activation_quantized_bytes",
        "packed_weight_contiguous_copy_bytes",
        "packed_weight_validation_bytes_scanned",
        "output_allocation_bytes",
    )
    medians = {
        key: statistics.median(profile.get(key, 0.0) for profile in component_sets)
        for key in keys
    }
    # Validation precedes the native computation. First-worker-start is nested
    # inside the remaining native wall and is not independently subtractable.
    medians["native_wall_after_validation_seconds"] = max(
        0.0,
        medians["native_call_wall_seconds"] - medians["packed_validation_seconds"],
    )
    return {
        "status": "completed",
        "scope": "full_model",
        "rows": 1,
        "requested_native_workers": threads,
        "instrumented_wall_seconds": {
            "samples": len(profiled),
            "median": statistics.median(profiled),
            "mad": _mad(profiled),
        },
        "uninstrumented_wall_seconds": {
            "samples": len(unprofiled),
            "median": statistics.median(unprofiled),
            "mad": _mad(unprofiled),
        },
        "instrumentation_wall_delta_seconds_paired_median": statistics.median(
            prof - unprof for prof, unprof in zip(profiled, unprofiled, strict=True)
        ),
        "component_totals_seconds_per_full_projection_sweep": medians,
        "effective_workers_observed_last_projection": backend.effective_worker_count,
        "timer_overlap_policy": "native wall contains validation and dispatch-to-first-worker-start timer; the latter is a nested start-delay diagnostic, not total scheduling or compute time; do not sum nested inclusive timers",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "checkpoint"), required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", default="1,8,32,128")
    parser.add_argument("--threads", default="1,4,8")
    parser.add_argument(
        "--backend",
        choices=(
            "packed-avx2-threaded",
            "packed-avx2-int32-threaded",
            "packed-avx2-int32-reuse-threaded",
        ),
        default="packed-avx2-threaded",
    )
    parser.add_argument("--scopes", default=",".join(SCOPES))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--time-budget-seconds", type=float, default=600)
    parser.add_argument("--seed", type=int, default=220221)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-profile-probe", action="store_true")
    parser.add_argument(
        "--debug", action="store_true", help="Print full diagnostics to stderr"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the full structured report to stdout"
    )
    args = parser.parse_args()
    try:
        rows = tuple(int(value) for value in args.rows.split(","))
        threads = tuple(int(value) for value in args.threads.split(","))
        scopes = tuple(args.scopes.split(","))
    except ValueError as error:
        parser.error(f"Invalid integer list: {error}")
    if (
        not rows
        or any(value < 1 or value > 128 for value in rows)
        or not threads
        or any(value not in THREADS for value in threads)
        or not scopes
        or any(value not in SCOPES for value in scopes)
        or args.repeats < 1
        or not 0 < args.time_budget_seconds <= 1200
    ):
        parser.error(
            "Rows must be in 1..128; threads/scopes must be supported; budget must be 0..1200 seconds"
        )
    if args.mode == "checkpoint" and not args.model.is_dir():
        parser.error(f"Checkpoint directory not found: {args.model}")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from bananamilkshakes.core.bitnet import (
        HF_REVISION,
        HF_WEIGHTS_SHA256,
        BitNetConfig,
    )

    config_path = args.model / "config.json"
    model_config = BitNetConfig.read(config_path)
    specs = projection_descriptors(model_config)
    run_config = {
        "schema_version": 1,
        "mode": args.mode,
        "source_fingerprints": _source_fingerprints(),
        "model_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "projection_specs": [
            {
                key: spec[key]
                for key in (
                    "name",
                    "in_features",
                    "out_features",
                    "packed_weight_bytes",
                )
            }
            for spec in specs
        ],
        "rows": rows,
        "threads": threads,
        "backend": args.backend,
        "scopes": scopes,
        "repeats": args.repeats,
        "seed": args.seed if args.mode == "synthetic" else None,
        "checkpoint_model_size_bytes": (args.model / "model.safetensors").stat().st_size
        if args.mode == "checkpoint"
        else None,
        "checkpoint_revision": HF_REVISION if args.mode == "checkpoint" else None,
        "checkpoint_weights_sha256": HF_WEIGHTS_SHA256
        if args.mode == "checkpoint"
        else None,
        "profiling_probe": not args.no_profile_probe,
    }
    identity = hashlib.sha256(
        json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    previous_results = {}
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("identity") != identity:
            parser.error("Cannot resume a report with a different workload identity")
        previous_results = {
            item["case_id"]: item for item in previous.get("results", [])
        }
    completed_ids = {
        key
        for key, item in previous_results.items()
        if item.get("status") == "completed"
    }
    report = {
        "schema_version": 1,
        "identity": identity,
        "configuration": run_config,
        "hardware": {
            "platform": sys.platform,
            "machine": os.uname().machine if hasattr(os, "uname") else None,
            "available_affinity_cpus": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "cache_topology_cpu0": _cache_topology(),
        },
        "measurement_policy": {
            "weights": "independent packed storage per projection; all weights retained in full_model mode",
            "synthetic_weights": "deterministic valid 2-bit ternary symbols; no shared matrix aliases",
            "activation_provenance": "independent deterministic synthetic BF16 activations"
            if args.mode == "synthetic"
            else "captured module inputs from one genuine local model forward over deterministic synthetic token IDs; token IDs and activations are not persisted",
            "cache": "warmup then repeated same buffers; no physical cold-cache claims",
            "logical_throughput": "packed bytes in selected scope divided by sweep wall time; not DRAM bandwidth",
            "profiling": "paired probe only, components contain nested wall timers as explicitly labeled",
            "production_behavior": "no production weights, numerical behavior, backend defaults or planner policy changed",
        },
        "allocated_complete_model_packed_weight_bytes": sum(
            spec["packed_weight_bytes"] for spec in specs
        ),
        "results": list(previous_results.values()),
        "profile_probe": None,
        "model_forward_attribution": None,
        "status": "in_progress",
    }
    started_at = time.perf_counter()
    if args.mode == "synthetic":
        modules, activations = _synthetic_modules(specs, args.seed)
        capture_seconds = None
        forward_attribution = None
        backend_setup_started = time.perf_counter()
        _attach_backend(modules, args.backend, 4)
        load_timings = {
            "native_backend_resolution_and_load_seconds": time.perf_counter()
            - backend_setup_started
        }
    else:
        modules, activations, capture_seconds, load_timings, forward_attribution = (
            _load_real_activations(args.model, max(rows), specs)
        )
    report["activation_capture_seconds"] = capture_seconds
    report["model_or_backend_setup_seconds"] = load_timings
    report["model_forward_attribution"] = forward_attribution
    report["numerical_parity_checks"] = _check_parity(
        specs, modules, activations, args.backend, 4
    )
    cases = [
        {
            "scope": scope,
            "rows": row,
            "threads": worker_count,
            "backend": args.backend,
            "repeats": args.repeats,
        }
        for scope in scopes
        for row in rows
        for worker_count in threads
    ]
    for case in cases:
        case_id = json.dumps(case, sort_keys=True, separators=(",", ":"))
        if case_id in completed_ids:
            continue
        if time.perf_counter() - started_at >= args.time_budget_seconds:
            break
        result = _run_case(
            case, specs, modules, activations, started_at, args.time_budget_seconds
        )
        if result is None:
            break
        result["case_id"] = case_id
        report["results"] = [
            item for item in report["results"] if item["case_id"] != case_id
        ]
        report["results"].append(result)
        _atomic_write(args.output, report)
        print(
            f"[Streaming] {case['scope']} rows={case['rows']} workers={case['threads']} "
            f"median={result['steady_state_sweep_seconds']['median']:.3f}s",
            file=sys.stderr,
            flush=True,
        )
    if (
        not args.no_profile_probe
        and time.perf_counter() - started_at < args.time_budget_seconds
    ):
        report["profile_probe"] = _profile_probe(
            specs, modules, activations, 4, args.backend
        )
    completed = sum(item.get("status") == "completed" for item in report["results"])
    report["elapsed_seconds"] = time.perf_counter() - started_at
    report["completion"] = {
        "completed_cases": completed,
        "requested_cases": len(cases),
        "remaining_case_ids": [
            json.dumps(case, sort_keys=True, separators=(",", ":"))
            for case in cases
            if json.dumps(case, sort_keys=True, separators=(",", ":"))
            not in {
                item["case_id"]
                for item in report["results"]
                if item.get("status") == "completed"
            }
        ],
        "automatic_budget_seconds": args.time_budget_seconds,
    }
    report["status"] = (
        "completed" if not report["completion"]["remaining_case_ids"] else "incomplete"
    )
    _atomic_write(args.output, report)
    print(
        f"[Streaming] {report['status']}: {completed}/{len(cases)} cases; "
        f"report={args.output}",
        file=sys.stderr,
    )
    if args.debug:
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
    if args.json:
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
