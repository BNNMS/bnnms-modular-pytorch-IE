"""Reproducible local CPU BitNet benchmark matrix with paired backend runs."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from cpu_affinity import apply_cpu_affinity, cpu_topology

BACKENDS = (
    "reference",
    "packed-scalar",
    "packed-avx2",
    "packed-avx2-tiled",
    "packed-avx2-threaded",
    "packed-avx2-int32",
    "packed-avx2-int32-threaded",
    "packed-avx2-int32-reuse",
    "packed-avx2-int32-reuse-threaded",
    "packed-avx512",
    "packed-avx512-threaded",
    "packed-lut-scalar",
    "packed-lut-threaded",
    "packed-lut-shared",
    "packed-lut-shared-threaded",
    "packed-lut-preindexed",
    "packed-lut-preindexed-threaded",
)
DEFAULT_THREADS = (1, 2, 4, 8, 16)


def thread_configurations(args, available_cpus):
    if args.thread_configs:
        if args.threads or args.native_threads or args.torch_threads:
            raise ValueError("Use --thread-configs or the separate thread lists")
        try:
            pairs = [tuple(map(int, value.split(":"))) for value in args.thread_configs]
        except ValueError as error:
            raise ValueError(
                "Thread configurations must use NATIVE:TORCH syntax"
            ) from error
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("Thread configurations must use NATIVE:TORCH syntax")
    else:
        legacy = list(
            args.threads
            or ([1] if args.native_threads or args.torch_threads else DEFAULT_THREADS)
        )
        natives = args.native_threads or legacy
        torches = args.torch_threads or legacy
        if len(natives) == 1:
            natives *= len(torches)
        if len(torches) == 1:
            torches *= len(natives)
        if len(natives) != len(torches):
            raise ValueError("Native and PyTorch thread lists must have equal lengths")
        pairs = list(zip(natives, torches, strict=True))
    if any(type(value) is not int or value < 1 for pair in pairs for value in pair):
        raise ValueError("Thread counts must be positive integers")
    if any(max(pair) > available_cpus for pair in pairs):
        raise ValueError(f"Thread counts cannot exceed {available_cpus} available CPUs")
    return pairs


def percentile95(values):
    return (
        sorted(values)[math.ceil(0.95 * len(values)) - 1] if len(values) >= 20 else None
    )


def median_absolute_deviation(values):
    if not values:
        return None
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)


def _profile_template():
    return dict.fromkeys(
        (
            "packed_kernel_seconds",
            "packed_validation_seconds",
            "int32_eligibility_scan_seconds",
            "int32_eligibility_fallbacks",
            "thread_scheduling_seconds",
            "lut_construction_seconds",
            "packed_weight_index_decoding_seconds",
            "lut_lookup_accumulation_seconds",
            "lut_workspace_bytes_peak",
            "lut_table_entries",
            "lut_group_size",
            "lut_output_tile_rows",
            "shared_lut_construction_seconds",
            "shared_lut_lookup_accumulation_worker_seconds",
            "shared_lut_output_write_worker_seconds",
            "shared_lut_workspace_bytes_peak",
            "packed_weight_preindex_seconds",
            "packed_weight_preindexed_storage_bytes",
            "packed_weight_logical_validation_bytes",
            "packed_weight_logical_compute_bytes",
            "derived_index_logical_bytes_read",
            "packed_weight_logical_bytes_read_estimate",
            "native_worker_count",
            "activation_quantization_seconds",
            "activation_quantization_calls",
            "activation_quantization_reuse_hits",
            "packed_weight_unpack_seconds",
            "temporary_uint8_allocation_seconds",
            "packed_byte_decode_and_validation_seconds",
            "temporary_bf16_allocation_and_conversion_seconds",
            "matrix_multiplication_seconds",
            "output_rescaling_seconds",
            "attention_seconds",
            "feed_forward_seconds",
            "kv_cache_concat_seconds",
        ),
        0.0,
    )


def _profile_timing_snapshot(profile):
    return {
        key: value
        for key, value in profile.items()
        if key.endswith("_seconds") and isinstance(value, (int, float))
    }


def _profile_timing_delta(before, after):
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in after}


def _run_tokens(
    model,
    tokens,
    generated,
    session_type,
    *,
    profile_timings=None,
    capture_profile=False,
    capture_token_ids=False,
):
    import torch

    session = session_type(model)
    decode_times = []
    generated_token_ids = []
    stream = None
    try:
        stream = session.generate_stream(tokens, generated)
        profile_before = (
            _profile_timing_snapshot(profile_timings)
            if capture_profile and profile_timings is not None
            else {}
        )
        prefill_profile = {}
        for index in range(generated):
            token_started = time.perf_counter()
            token = next(stream)
            if capture_token_ids:
                generated_token_ids.append(token.detach().cpu())
            elapsed = time.perf_counter() - token_started
            if index == 0:
                prefill_seconds = elapsed
                if capture_profile and profile_timings is not None:
                    current = _profile_timing_snapshot(profile_timings)
                    prefill_profile = _profile_timing_delta(profile_before, current)
                    profile_before = current
            else:
                decode_times.append(elapsed)
        generated_ids = (
            torch.cat(generated_token_ids, dim=-1) if capture_token_ids else None
        )
        if capture_profile:
            current = (
                _profile_timing_snapshot(profile_timings)
                if profile_timings is not None
                else {}
            )
            result = (
                prefill_seconds,
                decode_times,
                {
                    "prefill": prefill_profile,
                    "decode": _profile_timing_delta(profile_before, current),
                },
            )
            return (*result, generated_ids) if capture_token_ids else result
        if capture_token_ids:
            return prefill_seconds, decode_times, generated_ids
        return prefill_seconds, decode_times
    finally:
        if stream is not None:
            stream.close()
        session.close()


def _backend_instance(model):
    return next(
        (
            module.execution_backend
            for module in model.modules()
            if module.__class__.__name__ == "BitLinear"
            and module.execution_backend is not None
        ),
        None,
    )


def _run_adaptive_comparison(args, parser, run_resumable_cases, configurations):
    if len(configurations) != 1:
        parser.error(
            "--compare-adaptive currently accepts exactly one thread configuration"
        )
    native_threads, torch_threads = configurations[0]
    cases = []
    for prompt_length in args.prompt_lengths:
        prompt = "Hello" + " banana" * max(prompt_length - 1, 0)
        for generated in args.generation_tokens:
            for sample in range(1, args.samples + 1):
                for backend in ("packed-avx2-threaded", "adaptive"):
                    detail = {
                        "backend": backend,
                        "prompt_tokens_requested": prompt_length,
                        "generation_tokens": generated,
                        "native_threads": native_threads
                        if backend != "adaptive"
                        else None,
                        "torch_threads": torch_threads
                        if backend != "adaptive"
                        else None,
                        "sample": sample,
                        "samples": args.samples,
                    }
                    case_id = json.dumps(detail, sort_keys=True)

                    def command(
                        output, backend=backend, prompt=prompt, generated=generated
                    ):
                        values = [
                            sys.executable,
                            str(Path(__file__).resolve().with_name("run_bitnet.py")),
                            "--model",
                            str(args.model),
                            "--prompt",
                            prompt,
                            "--max-new-tokens",
                            str(generated),
                            "--device",
                            "cpu",
                            "--hardware-profile",
                            "auto" if backend == "adaptive" else "off",
                            "--benchmark-result-json",
                            str(output),
                        ]
                        if backend == "adaptive":
                            values.extend(
                                (
                                    "--adaptive-execution",
                                    "on",
                                    "--hardware-profile-budget",
                                    str(args.adaptive_profile_budget),
                                )
                            )
                            if args.adaptive_profile_dir:
                                values.extend(
                                    (
                                        "--hardware-profile-dir",
                                        str(args.adaptive_profile_dir),
                                    )
                                )
                        else:
                            values.extend(
                                (
                                    "--backend",
                                    backend,
                                    "--native-threads",
                                    str(native_threads),
                                    "--torch-threads",
                                    str(torch_threads),
                                    "--torch-interop-threads",
                                    str(args.torch_interop_threads),
                                )
                            )
                        if args.cpu_affinity:
                            values.extend(("--cpu-affinity", args.cpu_affinity))
                        return values

                    cases.append({"id": case_id, "detail": detail, "command": command})
    configuration = {
        key: value
        for key, value in vars(args).items()
        if key
        not in {
            "output",
            "resume",
            "resumable",
            "case_timeout",
            "total_timeout",
        }
    }
    try:
        run_resumable_cases(
            root=Path(__file__).resolve().parents[1],
            entrypoint=__file__,
            output=args.output,
            output_field="results",
            cases=cases,
            configuration=configuration,
            resume=args.resume,
            case_timeout=args.case_timeout or 180,
            total_timeout=args.total_timeout,
        )
    except ValueError as error:
        parser.error(str(error))


def _run_resumable(args, parser, backends, configurations):
    from resumable_cases import run_resumable_cases

    if args.compare_adaptive:
        return _run_adaptive_comparison(
            args, parser, run_resumable_cases, configurations
        )

    cases = []
    for backend in backends:
        for native_threads, torch_threads in configurations:
            for prompt_length in args.prompt_lengths:
                for generated in args.generation_tokens:
                    detail = {
                        "backend": backend,
                        "share_activation_quantization": args.share_activation_quantization,
                        "capture_greedy_token_hash": args.capture_greedy_token_hash,
                        "prompt_tokens": prompt_length,
                        "generation_tokens": generated,
                        "native_threads": native_threads,
                        "torch_threads": torch_threads,
                        "samples": args.samples,
                    }
                    case_id = json.dumps(detail, sort_keys=True)

                    def command(output, detail=detail):
                        values = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--model",
                            str(args.model),
                            "--output",
                            str(output),
                            "--backend",
                            detail["backend"],
                            "--thread-configs",
                            f"{detail['native_threads']}:{detail['torch_threads']}",
                            "--torch-interop-threads",
                            str(args.torch_interop_threads),
                            "--prompt-lengths",
                            str(detail["prompt_tokens"]),
                            "--generation-tokens",
                            str(detail["generation_tokens"]),
                            "--samples",
                            str(args.samples),
                            "--skip-startup-probes",
                        ]
                        if args.cpu_affinity:
                            values.extend(("--cpu-affinity", args.cpu_affinity))
                        if args.profile_native:
                            values.append("--profile-native")
                        if args.share_activation_quantization:
                            values.append("--share-activation-quantization")
                        if args.capture_greedy_token_hash:
                            values.append("--capture-greedy-token-hash")
                        return values

                    cases.append({"id": case_id, "detail": detail, "command": command})
    config = {
        key: value
        for key, value in vars(args).items()
        if key
        not in {
            "output",
            "resume",
            "resumable",
            "case_timeout",
            "skip_startup_probes",
            "total_timeout",
        }
    }
    try:
        run_resumable_cases(
            root=Path(__file__).resolve().parents[1],
            entrypoint=__file__,
            output=args.output,
            output_field="results",
            cases=cases,
            configuration=config,
            resume=args.resume,
            case_timeout=args.case_timeout,
            total_timeout=args.total_timeout,
        )
    except ValueError as error:
        parser.error(str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", default="bitnet-benchmark.json", type=Path)
    parser.add_argument("--preset", choices=("quick", "extended"), default="quick")
    parser.add_argument("--backend", choices=(*BACKENDS, "auto", "all"))
    parser.add_argument("--backends", nargs="+", choices=BACKENDS)
    parser.add_argument("--threads", nargs="+", type=int)
    parser.add_argument("--native-threads", nargs="+", type=int)
    parser.add_argument("--torch-threads", nargs="+", type=int)
    parser.add_argument("--thread-configs", nargs="+", metavar="NATIVE:TORCH")
    parser.add_argument("--torch-interop-threads", type=int, default=1)
    parser.add_argument("--prompt-lengths", nargs="+", type=int)
    parser.add_argument("--generation-tokens", nargs="+", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resumable",
        action="store_true",
        help="Persist each matrix case for later --resume",
    )
    parser.add_argument("--case-timeout", type=float)
    parser.add_argument(
        "--total-timeout",
        type=float,
        help="Bound total resumable matrix wall time while preserving completed cases",
    )
    parser.add_argument(
        "--compare-adaptive",
        action="store_true",
        help="Resumably compare explicit AVX2 CPU execution with the saved adaptive plan",
    )
    parser.add_argument("--adaptive-profile-dir", type=Path)
    parser.add_argument("--adaptive-profile-budget", type=float, default=2.0)
    parser.add_argument(
        "--profile-native",
        action="store_true",
        help="Enable detailed native timing counters (diagnostic overhead; default is uninstrumented)",
    )
    parser.add_argument(
        "--share-activation-quantization",
        action="store_true",
        help="Opt in to scoped exact fixed-point reuse for identical QKV and gate/up inputs",
    )
    parser.add_argument(
        "--capture-greedy-token-hash",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--skip-startup-probes", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--cpu-affinity", help="Restrict all benchmark processes to logical CPU IDs"
    )
    args = parser.parse_args()
    if args.backend and args.backends:
        parser.error("Use --backend or --backends, not both")
    if args.compare_adaptive and (args.backend or args.backends):
        parser.error("--compare-adaptive selects its own AVX2 and adaptive cases")
    if args.compare_adaptive and args.share_activation_quantization:
        parser.error("--compare-adaptive does not combine with quantization reuse")
    if args.compare_adaptive and args.adaptive_profile_budget < 0:
        parser.error("Adaptive profiling budget must be nonnegative")
    if args.backend == "all":
        backends = BACKENDS
    elif args.backends:
        backends = tuple(args.backends)
    elif args.backend:
        backends = (args.backend,)
    elif args.preset == "quick":
        backends = ("packed-avx2-threaded", "packed-lut-threaded")
    else:
        backends = BACKENDS
    if args.share_activation_quantization and "reference" in backends:
        parser.error("Shared activation quantization requires native backends only")
    args.prompt_lengths = args.prompt_lengths or (
        [8, 32] if args.preset == "quick" else [8, 32, 128, 512, 1024]
    )
    args.generation_tokens = args.generation_tokens or (
        [8] if args.preset == "quick" else [8, 16]
    )
    if args.samples is None:
        args.samples = 3 if args.preset == "quick" else 20
    if (
        args.thread_configs is None
        and args.threads is None
        and args.native_threads is None
        and args.torch_threads is None
    ):
        args.thread_configs = (
            ["4:1", "8:1"] if args.preset == "quick" else ["1:1", "4:1", "6:1", "8:1"]
        )

    if args.compare_adaptive and all(
        value is None
        for value in (
            args.thread_configs,
            args.threads,
            args.native_threads,
            args.torch_threads,
        )
    ):
        args.thread_configs = ["4:1"]
    if (
        args.samples < 1
        or any(n < 1 for n in args.prompt_lengths + args.generation_tokens)
        or args.torch_interop_threads < 1
    ):
        parser.error("All matrix values must be positive")
    try:
        effective_cpus = apply_cpu_affinity(args.cpu_affinity)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    try:
        configurations = thread_configurations(args, len(effective_cpus))
    except ValueError as error:
        parser.error(str(error))

    if args.compare_adaptive:
        args.resumable = True
    if args.resumable or args.resume or args.case_timeout is not None:
        _run_resumable(args, parser, backends, configurations)
        return
    if args.compare_adaptive:
        parser.error("--compare-adaptive requires resumable execution")

    import torch
    from bitnet_threads import configure_torch_threads

    try:
        _, effective_interop_threads = configure_torch_threads(
            torch, configurations[0][1], args.torch_interop_threads
        )
    except RuntimeError as error:
        parser.error(str(error))

    from run_bitnet import _peak_ram_bytes
    from transformers import AutoTokenizer

    from bananamilkshakes.core.bitnet import load_bitnet
    from bananamilkshakes.runtime.inference import InferenceSession

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.clean_up_tokenization_spaces = False

    startups = {}
    if args.skip_startup_probes:
        for native_threads, torch_threads in configurations:
            for backend in backends:
                startups[native_threads, torch_threads, backend] = (
                    None,
                    {
                        "model_loading_seconds": None,
                        "python_and_dependency_import_seconds": None,
                        "peak_process_ram_bytes": None,
                    },
                )
    else:
        for native_threads, torch_threads in configurations:
            for backend in backends:
                with tempfile.TemporaryDirectory() as temporary:
                    stats_path = Path(temporary) / "startup.json"
                    command = [
                        sys.executable,
                        str(Path(__file__).with_name("run_bitnet.py")),
                        "--model",
                        str(args.model),
                        "--prompt",
                        "Hello",
                        "--threads",
                        "1",
                        "--native-threads",
                        str(native_threads),
                        "--torch-threads",
                        str(torch_threads),
                        "--torch-interop-threads",
                        str(args.torch_interop_threads),
                        *(
                            ["--cpu-affinity", args.cpu_affinity]
                            if args.cpu_affinity
                            else []
                        ),
                        "--device",
                        "cpu",
                        "--backend",
                        backend,
                        "--stats-json",
                        str(stats_path),
                        "--startup-only",
                        "--hardware-profile",
                        "off",
                    ]
                    if args.share_activation_quantization:
                        command.append("--share-activation-quantization")
                    startup_start = time.perf_counter()
                    subprocess.run(command, check=True, capture_output=True, text=True)
                    startup_wall_seconds = time.perf_counter() - startup_start
                    startup_stats = json.loads(stats_path.read_text(encoding="utf-8"))
                startups[native_threads, torch_threads, backend] = (
                    startup_wall_seconds,
                    startup_stats,
                )

    torch.set_num_threads(configurations[0][1])
    model = load_bitnet(args.model, device="cpu", backend="reference")
    backend_setup = {}
    for backend in backends:
        started = time.perf_counter()
        selected = model.set_execution_backend(backend)
        backend_setup[backend] = (time.perf_counter() - started, selected)
    if args.share_activation_quantization:
        if "reference" in backends:
            parser.error("Shared activation quantization requires native backends only")
        model.set_shared_activation_quantization(True)

    results = []
    for native_threads, torch_threads in configurations:
        torch.set_num_threads(torch_threads)
        for prompt_length in args.prompt_lengths:
            prompt_text = "Benchmark prompt. " * prompt_length
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )["input_ids"]
            tokens = tokens[:, :prompt_length].contiguous()
            if tokens.size(1) != prompt_length:
                parser.error("Prompt length exceeds tokenizer chat template output")
            prompt_token_ids_sha256 = hashlib.sha256(
                tokens.numpy().tobytes()
            ).hexdigest()
            for generated in args.generation_tokens:
                samples = {backend: [] for backend in backends}
                prefill_samples = {backend: [] for backend in backends}
                decode_samples = {backend: [] for backend in backends}
                kernel_samples = {backend: [] for backend in backends}
                validation_samples = {backend: [] for backend in backends}
                scheduling_samples = {backend: [] for backend in backends}
                native_profile_samples = {backend: [] for backend in backends}
                phase_profile_samples = {backend: [] for backend in backends}
                worker_samples = {backend: [] for backend in backends}
                execution_metadata = {}
                cpu_samples = {backend: [] for backend in backends}
                dispatch_samples = {}
                dispatch_output_tokens = {}
                pair_parity_enabled = {
                    "packed-avx2-threaded",
                    "packed-avx2-int32-threaded",
                }.issubset(backends)
                sample_durations = []
                profile = _profile_template()
                for module in model.modules():
                    if module.__class__.__name__ in {
                        "BitLinear",
                        "_Attention",
                        "_Block",
                    }:
                        module.profile_timings = (
                            profile if args.profile_native else None
                        )
                for backend in backends:
                    selected = model.set_execution_backend(
                        backend, threads=native_threads
                    )
                    dispatch_started = time.perf_counter()
                    if args.capture_greedy_token_hash or {
                        "packed-avx2-threaded",
                        "packed-avx2-int32-threaded",
                    }.issubset(backends):
                        _, _, dispatch_output_tokens[backend] = _run_tokens(
                            model,
                            tokens,
                            generated,
                            InferenceSession,
                            capture_token_ids=True,
                        )
                    else:
                        _run_tokens(model, tokens, generated, InferenceSession)
                    dispatch_samples[backend] = time.perf_counter() - dispatch_started
                greedy_parity = {}
                if pair_parity_enabled:
                    reference_tokens = dispatch_output_tokens["packed-avx2-threaded"]
                    for backend in (
                        "packed-avx2-threaded",
                        "packed-avx2-int32-threaded",
                    ):
                        token_ids = dispatch_output_tokens[backend]
                        greedy_parity[backend] = torch.equal(
                            reference_tokens, token_ids
                        )
                    if not all(greedy_parity.values()):
                        raise RuntimeError(
                            "INT32 AVX2 greedy output differs from AVX2 INT64"
                        )
                for sample in range(args.samples):
                    order = (
                        backends[sample % len(backends) :]
                        + backends[: sample % len(backends)]
                    )
                    for backend in order:
                        eta = (
                            statistics.mean(sample_durations)
                            * (args.samples * len(backends) - len(sample_durations))
                            if len(sample_durations) >= 2
                            else None
                        )
                        print(
                            f"sample {sample + 1}/{args.samples} backend={backend} "
                            f"prompt={prompt_length} native={native_threads} torch={torch_threads} "
                            + (f"eta={eta:.1f}s" if eta is not None else "eta=pending"),
                            file=sys.stderr,
                            flush=True,
                        )
                        model.set_execution_backend(backend, threads=native_threads)
                        profile.update(_profile_template())
                        before = time.perf_counter()
                        cpu_before = time.process_time()
                        if args.profile_native:
                            prefill_seconds, decode_times, phase_profiles = _run_tokens(
                                model,
                                tokens,
                                generated,
                                InferenceSession,
                                profile_timings=profile,
                                capture_profile=True,
                            )
                            phase_profile_samples[backend].append(phase_profiles)
                        else:
                            prefill_seconds, decode_times = _run_tokens(
                                model, tokens, generated, InferenceSession
                            )
                        from bananamilkshakes.core.bitnet_backend import (
                            backend_runtime_metadata,
                        )

                        runtime_backend = _backend_instance(model)
                        runtime_info = backend_runtime_metadata(
                            backend, runtime_backend
                        )
                        execution_metadata[backend] = runtime_info
                        worker_samples[backend].append(
                            runtime_info["effective_worker_count_last_dispatch"]
                        )
                        elapsed = time.perf_counter() - before
                        sample_durations.append(elapsed)
                        samples[backend].append(elapsed)
                        prefill_samples[backend].append(prefill_seconds)
                        decode_samples[backend].append(decode_times)
                        kernel_samples[backend].append(profile["packed_kernel_seconds"])
                        validation_samples[backend].append(
                            profile["packed_validation_seconds"]
                        )
                        scheduling_samples[backend].append(
                            profile["thread_scheduling_seconds"]
                        )
                        native_profile_samples[backend].append(dict(profile))
                        cpu_samples[backend].append(
                            (time.process_time() - cpu_before) / elapsed * 100
                        )
                for backend in backends:
                    startup_wall_seconds, startup_stats = startups[
                        native_threads, torch_threads, backend
                    ]
                    setup_seconds, selected = backend_setup[backend]
                    native_profiled = any(kernel_samples[backend])
                    validation_profiled = selected in {
                        "packed-avx2-tiled",
                        "packed-avx2-threaded",
                        "packed-avx2-int32",
                        "packed-avx2-int32-threaded",
                        "packed-avx512",
                        "packed-avx512-threaded",
                        "packed-lut-scalar",
                        "packed-lut-threaded",
                        "packed-lut-shared",
                        "packed-lut-shared-threaded",
                        "packed-lut-preindexed",
                        "packed-lut-preindexed-threaded",
                    }
                    lut_profiled = (
                        selected
                        in {
                            "packed-lut-scalar",
                            "packed-lut-threaded",
                        }
                        and native_profiled
                    )
                    shared_lut_profiled = (
                        selected.startswith(
                            ("packed-lut-shared", "packed-lut-preindexed")
                        )
                        and native_profiled
                    )
                    packed_bytes = sum(
                        module.weight.numel()
                        for module in model.modules()
                        if module.__class__.__name__ == "BitLinear"
                    )
                    projected_kernel_seconds = statistics.median(
                        kernel_samples[backend]
                    )
                    phase_profile_medians = None
                    if native_profiled:
                        phase_profile_medians = {
                            phase: {
                                key: statistics.median(
                                    sample[phase].get(key, 0.0)
                                    for sample in phase_profile_samples[backend]
                                )
                                for key in _profile_timing_snapshot(
                                    native_profile_samples[backend][0]
                                )
                            }
                            for phase in ("prefill", "decode")
                        }
                    estimated_packed_bytes = packed_bytes * (
                        prompt_length + max(generated - 1, 0)
                    )
                    median_prefill = statistics.median(prefill_samples[backend])
                    steady_decode = [
                        item
                        for sample_times in decode_samples[backend]
                        for item in sample_times
                    ]
                    decode_sample_medians = [
                        statistics.median(sample_times)
                        for sample_times in decode_samples[backend]
                        if sample_times
                    ]
                    median_decode = (
                        statistics.median(steady_decode) if steady_decode else None
                    )
                    workspace_bytes = max(
                        (
                            prompt_length
                            * (
                                module.in_features * 4
                                + module.out_features * (8 + 4 + 4 + 2)
                            )
                            for module in model.modules()
                            if module.__class__.__name__ == "BitLinear"
                        ),
                        default=0,
                    )
                    results.append(
                        {
                            "backend_requested": backend,
                            "selected_backend": selected,
                            "shared_activation_quantization": args.share_activation_quantization,
                            "threads": native_threads
                            if native_threads == torch_threads
                            else None,
                            "native_threads_requested": native_threads,
                            "native_threads_effective": max(
                                (
                                    value
                                    for value in worker_samples[backend]
                                    if value is not None
                                ),
                                default=None,
                            ),
                            "native_worker_pool_size_configured": execution_metadata[
                                backend
                            ]["native_worker_count_configured"],
                            "torch_threads_requested": torch_threads,
                            "torch_threads_effective": torch.get_num_threads(),
                            "torch_interop_threads_requested": args.torch_interop_threads,
                            "torch_interop_threads_effective": effective_interop_threads,
                            "effective_cpu_affinity": effective_cpus,
                            "native_worker_count": max(
                                (
                                    value
                                    for value in worker_samples[backend]
                                    if value is not None
                                ),
                                default=None,
                            ),
                            "effective_native_worker_count": max(
                                (
                                    value
                                    for value in worker_samples[backend]
                                    if value is not None
                                ),
                                default=None,
                            ),
                            "native_execution_metadata": execution_metadata[backend],
                            "prompt_tokens": prompt_length,
                            "actual_prompt_tokens": int(tokens.size(1)),
                            "prompt_token_ids_sha256": prompt_token_ids_sha256,
                            "generated_tokens": generated,
                            "actual_generated_tokens": generated,
                            "greedy_output_exactly_matches_avx2_int64": greedy_parity.get(
                                backend
                            ),
                            "greedy_output_token_ids_sha256": hashlib.sha256(
                                dispatch_output_tokens[backend].numpy().tobytes()
                            ).hexdigest()
                            if backend in dispatch_output_tokens
                            else None,
                            "model_load_seconds": startup_stats[
                                "model_loading_seconds"
                            ],
                            "backend_compilation_or_setup_seconds": startup_stats.get(
                                "backend_setup_seconds", 0
                            ),
                            "backend_setup_cached_seconds": setup_seconds,
                            "first_dispatch_seconds": dispatch_samples[backend],
                            "fresh_process_startup_wall_seconds": startup_wall_seconds,
                            "fresh_process_import_seconds": startup_stats[
                                "python_and_dependency_import_seconds"
                            ],
                            "startup_process_peak_ram_bytes": startup_stats[
                                "peak_process_ram_bytes"
                            ],
                            "process_cpu_utilization_median_percent": statistics.median(
                                cpu_samples[backend]
                            ),
                            "prefill_median_seconds": median_prefill,
                            "prefill_sample_seconds": prefill_samples[backend],
                            "prefill_mad_seconds": median_absolute_deviation(
                                prefill_samples[backend]
                            ),
                            "prefill_p95_seconds": percentile95(
                                prefill_samples[backend]
                            ),
                            "prefill_tokens_per_second": prompt_length / median_prefill,
                            "warm_time_to_first_token_seconds": median_prefill,
                            "cached_decode_median_seconds": median_decode,
                            "cached_decode_sample_median_seconds": decode_sample_medians,
                            "cached_decode_mad_seconds": median_absolute_deviation(
                                decode_sample_medians
                            ),
                            "cached_decode_p95_seconds": percentile95(steady_decode),
                            "inter_token_latency_median_seconds": median_decode,
                            "inter_token_latency_p95_seconds": percentile95(
                                steady_decode
                            ),
                            "cached_decode_tokens_per_second": 1 / median_decode
                            if median_decode
                            else None,
                            "native_profile_status": "available"
                            if native_profiled
                            else (
                                "disabled"
                                if not args.profile_native
                                else "unavailable_or_not_used"
                            ),
                            "native_instrumentation": (
                                "enabled-diagnostic"
                                if args.profile_native
                                else "disabled"
                            ),
                            "phase_profile_medians": phase_profile_medians,
                            "packed_kernel_median_seconds": statistics.median(
                                kernel_samples[backend]
                            )
                            if native_profiled
                            else None,
                            "estimated_logical_packed_weight_bytes_read": (
                                estimated_packed_bytes if native_profiled else None
                            ),
                            "estimated_packed_weight_bandwidth_gb_per_second": (
                                estimated_packed_bytes / projected_kernel_seconds / 1e9
                                if native_profiled and projected_kernel_seconds > 0
                                else None
                            ),
                            "packed_validation_median_seconds": statistics.median(
                                validation_samples[backend]
                            )
                            if native_profiled and validation_profiled
                            else None,
                            "thread_scheduling_median_seconds": statistics.median(
                                scheduling_samples[backend]
                            )
                            if native_profiled and validation_profiled
                            else None,
                            "activation_quantization_median_seconds": statistics.median(
                                sample["activation_quantization_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if native_profiled
                            else None,
                            "activation_quantization_calls_median": statistics.median(
                                sample["activation_quantization_calls"]
                                for sample in native_profile_samples[backend]
                            )
                            if native_profiled
                            else None,
                            "activation_quantization_reuse_hits_median": statistics.median(
                                sample["activation_quantization_reuse_hits"]
                                for sample in native_profile_samples[backend]
                            )
                            if native_profiled
                            else None,
                            "output_rescaling_median_seconds": statistics.median(
                                sample["output_rescaling_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if native_profiled
                            else None,
                            "lut_profile_status": "available"
                            if lut_profiled or shared_lut_profiled
                            else (
                                "disabled"
                                if not args.profile_native
                                else "unavailable_or_not_used"
                            ),
                            "lut_construction_median_seconds": statistics.median(
                                sample["lut_construction_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if lut_profiled
                            else None,
                            "packed_weight_index_decoding_median_seconds": statistics.median(
                                sample["packed_weight_index_decoding_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if lut_profiled
                            else None,
                            "lut_lookup_accumulation_median_seconds": statistics.median(
                                sample["lut_lookup_accumulation_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if lut_profiled
                            else None,
                            "lut_workspace_bytes_peak": max(
                                sample["lut_workspace_bytes_peak"]
                                for sample in native_profile_samples[backend]
                            )
                            if lut_profiled
                            else None,
                            "lut_group_size": 3 if lut_profiled else None,
                            "lut_table_entries": 27 if lut_profiled else None,
                            "lut_output_tile_rows": 16 if lut_profiled else None,
                            "shared_lut_profile_status": "available"
                            if shared_lut_profiled
                            else (
                                "disabled"
                                if not args.profile_native
                                else "unavailable_or_not_used"
                            ),
                            "shared_lut_construction_worker_seconds": statistics.median(
                                sample["shared_lut_construction_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "shared_lut_lookup_accumulation_worker_seconds": statistics.median(
                                sample["shared_lut_lookup_accumulation_worker_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "shared_lut_output_write_worker_seconds": statistics.median(
                                sample["shared_lut_output_write_worker_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "shared_lut_workspace_bytes_peak": max(
                                sample["shared_lut_workspace_bytes_peak"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "packed_weight_preindex_seconds": statistics.median(
                                sample["packed_weight_preindex_seconds"]
                                for sample in native_profile_samples[backend]
                            )
                            if selected.startswith("packed-lut-preindexed")
                            and native_profiled
                            else None,
                            "packed_weight_preindexed_storage_bytes": max(
                                sample["packed_weight_preindexed_storage_bytes"]
                                for sample in native_profile_samples[backend]
                            )
                            if selected.startswith("packed-lut-preindexed")
                            and native_profiled
                            else None,
                            "packed_weight_logical_validation_bytes": max(
                                sample["packed_weight_logical_validation_bytes"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "packed_weight_logical_compute_bytes": max(
                                sample["packed_weight_logical_compute_bytes"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "derived_index_logical_bytes_read": max(
                                sample["derived_index_logical_bytes_read"]
                                for sample in native_profile_samples[backend]
                            )
                            if selected.startswith("packed-lut-preindexed")
                            and native_profiled
                            else None,
                            "packed_weight_logical_bytes_read_estimate": max(
                                sample["packed_weight_logical_bytes_read_estimate"]
                                for sample in native_profile_samples[backend]
                            )
                            if shared_lut_profiled
                            else None,
                            "peak_process_ram_bytes": _peak_ram_bytes(),
                            "packed_weight_storage_bytes": packed_bytes,
                            "temporary_workspace_peak_bytes_estimate": workspace_bytes,
                            "warm_generation_median_seconds": statistics.median(
                                samples[backend]
                            ),
                            "warm_generation_sample_seconds": samples[backend],
                            "warm_generation_mad_seconds": median_absolute_deviation(
                                samples[backend]
                            ),
                            "warm_generation_p95_seconds": percentile95(
                                samples[backend]
                            ),
                            "samples": len(samples[backend]),
                        }
                    )
    payload = {
        "model": str(args.model),
        "device": "cpu",
        "shared_activation_quantization": args.share_activation_quantization,
        "greedy_token_hash_capture": args.capture_greedy_token_hash,
        "thread_configurations": [
            {"native_threads": native, "torch_threads": intra}
            for native, intra in configurations
        ],
        "torch_interop_threads": effective_interop_threads,
        "cpu_topology": cpu_topology(),
        "effective_cpu_affinity": effective_cpus,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "cases": len(results)}))


if __name__ == "__main__":
    main()
