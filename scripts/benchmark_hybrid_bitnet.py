"""Compare CPU packed inference with experimental GPU-prefill/CPU-decode."""

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from cpu_affinity import apply_cpu_affinity, cpu_topology


@contextmanager
def _cpu_prefill(model):
    device = model._prefill_device
    model._prefill_device = None
    try:
        yield
    finally:
        model._prefill_device = device


def _run(model, tokens, generated, session_type):
    session = session_type(model)
    decode = []
    stream = None
    started = time.perf_counter()
    try:
        stream = session.generate_stream(tokens, generated)
        for index in range(generated):
            before = time.perf_counter()
            next(stream)
            elapsed = time.perf_counter() - before
            if index == 0:
                prefill = elapsed
            else:
                decode.append(elapsed)
        return prefill, decode, time.perf_counter() - started
    finally:
        if stream is not None:
            stream.close()
        session.close()


def _teacher_forced(model, prompt, continuation, session_type):
    session = session_type(model)
    decode = []
    try:
        session.prefill_for_generation(prompt)
        cache = [
            [
                {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "stride": list(tensor.stride()),
                    "contiguous": tensor.is_contiguous(),
                    "storage_bytes": tensor.untyped_storage().nbytes(),
                }
                for tensor in layer
            ]
            for layer in session._cache
        ]
        for index in range(continuation.size(1)):
            started = time.perf_counter()
            session.decode(continuation[:, index : index + 1])
            decode.append(time.perf_counter() - started)
        return {"decode_seconds": decode, "prefill_cache_layout": cache}
    finally:
        session.close()


def _summary(
    samples,
    prompt_tokens,
    generated,
    *,
    cpu_utilization=None,
    profiles=None,
    native_backend=False,
    validation_profiled=False,
):
    prefill = [sample[0] for sample in samples]
    decode = [value for sample in samples for value in sample[1]]
    total = [sample[2] for sample in samples]
    result = {
        "samples": len(samples),
        "prefill_median_seconds": statistics.median(prefill),
        "prefill_tokens_per_second": prompt_tokens / statistics.median(prefill),
        "time_to_first_token_seconds": statistics.median(prefill),
        "decode_median_seconds": statistics.median(decode) if decode else None,
        "decode_tokens_per_second": 1 / statistics.median(decode) if decode else None,
        "total_median_seconds": statistics.median(total),
        "per_request": [
            {"prefill_seconds": p, "decode_seconds": d, "total_seconds": t}
            for p, d, t in samples
        ],
    }
    if cpu_utilization is not None:
        result["process_cpu_utilization_median_percent"] = statistics.median(
            cpu_utilization
        )
    if profiles:
        native_profiled = (
            any(sample.get("packed_kernel_seconds", 0.0) > 0 for sample in profiles)
            and native_backend
        )
        result["native_profile_status"] = (
            "available" if native_profiled else ("unavailable_or_not_used")
        )
        result["packed_kernel_seconds_median"] = (
            statistics.median(sample["packed_kernel_seconds"] for sample in profiles)
            if native_profiled
            else None
        )
        result["packed_validation_seconds_median"] = (
            statistics.median(
                sample["packed_validation_seconds"] for sample in profiles
            )
            if native_profiled and validation_profiled
            else None
        )
        result["thread_scheduling_seconds_median"] = (
            statistics.median(
                sample["thread_scheduling_seconds"] for sample in profiles
            )
            if native_profiled and validation_profiled
            else None
        )
        for key in (
            "activation_quantization_seconds",
            "output_rescaling_seconds",
        ):
            result[f"{key}_median"] = (
                statistics.median(sample.get(key, 0.0) for sample in profiles)
                if native_profiled
                else None
            )
        lut_profiled = native_profiled and any(
            sample.get("lut_construction_seconds", 0.0) > 0 for sample in profiles
        )
        result["lut_profile_status"] = (
            "available" if lut_profiled else "unavailable_or_not_used"
        )
        for key in (
            "lut_construction_seconds",
            "packed_weight_index_decoding_seconds",
            "lut_lookup_accumulation_seconds",
        ):
            result[f"{key}_median"] = (
                statistics.median(sample.get(key, 0.0) for sample in profiles)
                if lut_profiled
                else None
            )
        for key in (
            "lut_workspace_bytes_peak",
            "lut_table_entries",
            "lut_group_size",
            "lut_output_tile_rows",
        ):
            result[key] = (
                max(sample.get(key, 0) for sample in profiles) if lut_profiled else None
            )
        shared_lut_profiled = native_profiled and any(
            sample.get("shared_lut_construction_seconds", 0.0) > 0
            for sample in profiles
        )
        result["shared_lut_profile_status"] = (
            "available" if shared_lut_profiled else "unavailable_or_not_used"
        )
        for key in (
            "shared_lut_construction_seconds",
            "shared_lut_lookup_accumulation_worker_seconds",
            "shared_lut_output_write_worker_seconds",
            "packed_weight_preindex_seconds",
        ):
            result[f"{key}_median"] = (
                statistics.median(sample.get(key, 0.0) for sample in profiles)
                if shared_lut_profiled
                else None
            )
        for key in (
            "packed_weight_preindexed_storage_bytes",
            "packed_weight_logical_validation_bytes",
            "packed_weight_logical_compute_bytes",
            "derived_index_logical_bytes_read",
            "packed_weight_logical_bytes_read_estimate",
        ):
            result[key] = (
                max(sample.get(key, 0) for sample in profiles)
                if shared_lut_profiled
                else None
            )
        result["shared_lut_workspace_bytes_peak"] = (
            max(sample.get("shared_lut_workspace_bytes_peak", 0) for sample in profiles)
            if shared_lut_profiled
            else None
        )
    return result


def _teacher_summary(samples, *, native_backend=False, validation_profiled=False):
    decode = [value for sample in samples for value in sample["decode_seconds"]]
    profiles = [sample["native_profile"] for sample in samples]
    native_profiled = native_backend and any(
        profile.get("packed_kernel_seconds", 0.0) > 0 for profile in profiles
    )
    result = {
        "samples": len(samples),
        "decode_samples": len(decode),
        "decode_median_seconds": statistics.median(decode) if decode else None,
        "decode_p95_seconds": (
            sorted(decode)[math.ceil(0.95 * len(decode)) - 1]
            if len(decode) >= 20
            else None
        ),
        "decode_tokens_per_second": 1 / statistics.median(decode) if decode else None,
        "prefill_cache_layout": samples[0]["prefill_cache_layout"] if samples else None,
        "per_sample_decode_seconds": [sample["decode_seconds"] for sample in samples],
        "native_profile_status": "available"
        if native_profiled
        else "unavailable_or_not_used",
    }
    for key in (
        "packed_kernel_seconds",
        "packed_validation_seconds",
        "thread_scheduling_seconds",
    ):
        supported = native_profiled and (
            key == "packed_kernel_seconds" or validation_profiled
        )
        result[f"{key}_median"] = (
            statistics.median(profile.get(key, 0.0) for profile in profiles)
            if supported
            else None
        )
    lut_profiled = native_profiled and any(
        profile.get("lut_construction_seconds", 0.0) > 0 for profile in profiles
    )
    result["lut_profile_status"] = (
        "available" if lut_profiled else "unavailable_or_not_used"
    )
    for key in (
        "lut_construction_seconds",
        "packed_weight_index_decoding_seconds",
        "lut_lookup_accumulation_seconds",
    ):
        result[f"{key}_median"] = (
            statistics.median(profile.get(key, 0.0) for profile in profiles)
            if lut_profiled
            else None
        )
    for key in (
        "lut_workspace_bytes_peak",
        "lut_table_entries",
        "lut_group_size",
        "lut_output_tile_rows",
    ):
        result[key] = (
            max(profile.get(key, 0) for profile in profiles) if lut_profiled else None
        )
    return result


def _native_profile_capabilities(model):
    backend = next(
        (
            module.execution_backend
            for module in model.modules()
            if module.__class__.__name__ == "BitLinear"
            and module.execution_backend is not None
        ),
        None,
    )
    return backend is not None, backend is not None and (
        backend.tiled or backend.lut or backend.shared
    )


def _weight_traffic(model, input_rows, kernel_seconds):
    packed_bytes = sum(
        module.weight.numel()
        for module in model.modules()
        if module.__class__.__name__ == "BitLinear"
    )
    profiled = kernel_seconds is not None and kernel_seconds > 0
    traffic = packed_bytes * input_rows if profiled else None
    return {
        "estimated_logical_packed_weight_bytes_read": traffic,
        "estimated_packed_weight_bandwidth_gb_per_second": (
            traffic / kernel_seconds / 1e9 if profiled else None
        ),
        "packed_weight_bandwidth_estimate_note": (
            "logical packed payload per activation row divided by profiled kernel time; excludes validation passes"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prefill-device", choices=("cuda", "rocm"), required=True)
    parser.add_argument("--decode-backend", default="packed-avx2-threaded")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--native-threads", type=int)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--torch-interop-threads", type=int)
    parser.add_argument("--include-gpu-reference", action="store_true")
    parser.add_argument("--cpu-affinity")
    parser.add_argument(
        "--prompt-lengths", nargs="+", type=int, default=[8, 32, 128, 512, 1024]
    )
    parser.add_argument("--generation-tokens", type=int, default=8)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=Path("bitnet-hybrid-benchmark.json")
    )
    parser.add_argument("--resumable", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-timeout", type=float)
    parser.add_argument(
        "--profile-native",
        action="store_true",
        help="Enable diagnostic native counters; adds timing overhead",
    )
    args = parser.parse_args()
    if not args.model.exists() or args.samples < 1 or args.generation_tokens < 1:
        parser.error("Model must exist and sample/thread/token counts must be positive")
    if any(length < 1 for length in args.prompt_lengths):
        parser.error("Prompt lengths must be positive")
    try:
        effective_cpus = apply_cpu_affinity(args.cpu_affinity)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    from bitnet_threads import configure_torch_threads, resolve_thread_counts

    try:
        native_threads, torch_threads, torch_interop_threads = resolve_thread_counts(
            args, len(effective_cpus)
        )
    except ValueError as error:
        parser.error(str(error))

    if args.resumable or args.resume or args.case_timeout is not None:
        from resumable_cases import run_resumable_cases

        cases = []
        for prompt_length in args.prompt_lengths:
            for backend in (args.decode_backend,):
                detail = {
                    "backend": backend,
                    "prompt_tokens": prompt_length,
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
                        "--prefill-device",
                        args.prefill_device,
                        "--decode-backend",
                        detail["backend"],
                        "--native-threads",
                        str(detail["native_threads"]),
                        "--torch-threads",
                        str(detail["torch_threads"]),
                        "--torch-interop-threads",
                        str(torch_interop_threads),
                        "--prompt-lengths",
                        str(detail["prompt_tokens"]),
                        "--generation-tokens",
                        str(args.generation_tokens),
                        "--samples",
                        str(args.samples),
                        "--output",
                        str(output),
                    ]
                    if args.include_gpu_reference:
                        values.append("--include-gpu-reference")
                    if args.profile_native:
                        values.append("--profile-native")
                    if args.cpu_affinity:
                        values.extend(("--cpu-affinity", args.cpu_affinity))
                    return values

                cases.append({"id": case_id, "detail": detail, "command": command})
        config = {
            key: value
            for key, value in vars(args).items()
            if key not in {"output", "resumable", "resume", "case_timeout"}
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
            )
        except ValueError as error:
            parser.error(str(error))
        return

    import torch

    try:
        effective_torch_threads, effective_interop_threads = configure_torch_threads(
            torch, torch_threads, torch_interop_threads
        )
    except RuntimeError as error:
        parser.error(str(error))

    from run_bitnet import _peak_ram_bytes
    from transformers import AutoTokenizer
    from verify_rocm import select_device

    from bananamilkshakes.core.bitnet import load_bitnet
    from bananamilkshakes.runtime.inference import InferenceSession

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.clean_up_tokenization_spaces = False
    started = time.perf_counter()
    model = load_bitnet(
        args.model,
        device="cpu",
        backend=args.decode_backend,
        native_threads=native_threads,
    )
    cpu_load_seconds = time.perf_counter() - started
    device = select_device(args.prefill_device)
    prompts = []
    for length in args.prompt_lengths:
        if length + args.generation_tokens > model.config.max_seq_len:
            parser.error(
                f"Prompt plus generation length {length} exceeds model context"
            )
        raw = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Benchmark prompt. " * length}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"]
        tokens = raw[:, :length].contiguous()
        if tokens.size(1) != length:
            parser.error(f"Could not make a {length}-token prompt")
        prompts.append((length, tokens))

    continuations = {}
    profile_keys = (
        "packed_kernel_seconds",
        "packed_validation_seconds",
        "thread_scheduling_seconds",
        "lut_construction_seconds",
        "packed_weight_index_decoding_seconds",
        "lut_lookup_accumulation_seconds",
        "lut_workspace_bytes_peak",
        "lut_table_entries",
        "lut_group_size",
        "lut_output_tile_rows",
        "native_worker_count",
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
    )
    cpu_profile = dict.fromkeys(profile_keys, 0.0) if args.profile_native else None
    for module in model.modules():
        if module.__class__.__name__ == "BitLinear":
            module.profile_timings = cpu_profile
    for length, tokens in prompts:
        greedy_session = InferenceSession(model)
        try:
            greedy_tokens = greedy_session.generate(tokens, args.generation_tokens)
            continuations[length] = greedy_tokens[:, tokens.size(1) : -1].contiguous()
        finally:
            greedy_session.close()

    started = time.perf_counter()
    model.configure_hybrid(
        prefill_device=device,
        decode_backend=args.decode_backend,
        threads=native_threads,
    )
    gpu_prepare_seconds = time.perf_counter() - started
    hybrid_profile = dict.fromkeys(profile_keys, 0.0) if args.profile_native else None
    for module in model.modules():
        if module.__class__.__name__ == "BitLinear":
            module.profile_timings = hybrid_profile
    results = []
    hybrid_by_length = {}
    for length, tokens in prompts:

        def cpu_run(prompt=tokens):
            with _cpu_prefill(model):
                return _run(model, prompt, args.generation_tokens, InferenceSession)

        warmup_started = time.perf_counter()
        cpu_run()
        cpu_warmup_seconds = time.perf_counter() - warmup_started
        warmup_started = time.perf_counter()
        _run(model, tokens, args.generation_tokens, InferenceSession)
        hybrid_warmup_seconds = time.perf_counter() - warmup_started

        cpu_samples, cpu_utilization, cpu_profiles = [], [], []
        hybrid_samples, hybrid_utilization, hybrid_profiles = [], [], []
        cpu_teacher, hybrid_teacher = [], []
        paired_order = []
        progress_durations = []
        metrics_before = model.hybrid_statistics()
        for sample in range(args.samples):
            order = ("cpu", "hybrid") if sample % 2 == 0 else ("hybrid", "cpu")
            paired_order.append(order)
            for mode in order:
                eta = (
                    statistics.mean(progress_durations)
                    * (args.samples * 2 - len(progress_durations))
                    if len(progress_durations) >= 2
                    else None
                )
                print(
                    f"sample {sample + 1}/{args.samples} mode={mode} backend={args.decode_backend} "
                    f"prompt={length} native={native_threads} torch={torch_threads} "
                    + (f"eta={eta:.1f}s" if eta is not None else "eta=pending"),
                    file=sys.stderr,
                    flush=True,
                )
                sample_started = time.perf_counter()
                if mode == "cpu":
                    if cpu_profile is not None:
                        cpu_profile.update(dict.fromkeys(profile_keys, 0.0))
                    before_cpu, before_wall = time.process_time(), time.perf_counter()
                    cpu_samples.append(cpu_run())
                    elapsed = time.perf_counter() - before_wall
                    cpu_utilization.append(
                        (time.process_time() - before_cpu) / elapsed * 100
                    )
                    if cpu_profile is not None:
                        cpu_profiles.append(dict(cpu_profile))
                else:
                    if hybrid_profile is not None:
                        hybrid_profile.update(dict.fromkeys(profile_keys, 0.0))
                    before_cpu, before_wall = time.process_time(), time.perf_counter()
                    hybrid_samples.append(
                        _run(model, tokens, args.generation_tokens, InferenceSession)
                    )
                    elapsed = time.perf_counter() - before_wall
                    hybrid_utilization.append(
                        (time.process_time() - before_cpu) / elapsed * 100
                    )
                    if hybrid_profile is not None:
                        hybrid_profiles.append(dict(hybrid_profile))
                progress_durations.append(time.perf_counter() - sample_started)
        metrics_after = model.hybrid_statistics()
        case_metrics = dict(metrics_after)
        for key in (
            "gpu_prefill_seconds",
            "gpu_prefill_device_seconds",
            "input_token_transfer_seconds",
            "prefill_synchronization_seconds",
            "kv_cache_transfer_seconds",
            "prefill_logits_transfer_seconds",
            "kv_cache_transfer_bytes",
            "prefill_logits_transfer_bytes",
            "input_token_transfer_bytes",
        ):
            case_metrics[key] -= metrics_before.get(key, 0)
        for sample in range(args.samples):
            order = ("cpu", "hybrid") if sample % 2 == 0 else ("hybrid", "cpu")
            for mode in order:
                print(
                    f"teacher-forced sample {sample + 1}/{args.samples} mode={mode} "
                    f"backend={args.decode_backend} prompt={length} "
                    f"native={native_threads} torch={torch_threads}",
                    file=sys.stderr,
                    flush=True,
                )
                if mode == "cpu":
                    with _cpu_prefill(model):
                        if cpu_profile is not None:
                            cpu_profile.update(dict.fromkeys(profile_keys, 0.0))
                        teacher = _teacher_forced(
                            model, tokens, continuations[length], InferenceSession
                        )
                        teacher["native_profile"] = dict(cpu_profile or {})
                        cpu_teacher.append(teacher)
                else:
                    if hybrid_profile is not None:
                        hybrid_profile.update(dict.fromkeys(profile_keys, 0.0))
                    teacher = _teacher_forced(
                        model, tokens, continuations[length], InferenceSession
                    )
                    teacher["native_profile"] = dict(hybrid_profile or {})
                    hybrid_teacher.append(teacher)
        result = {
            "prompt_tokens": length,
            "generation_tokens": args.generation_tokens,
            "native_threads_requested": native_threads,
            "native_threads_effective": model.effective_native_worker_count,
            "torch_threads_requested": torch_threads,
            "torch_threads_effective": effective_torch_threads,
            "torch_interop_threads_requested": torch_interop_threads,
            "torch_interop_threads_effective": effective_interop_threads,
            "paired_sample_order": paired_order,
            "cpu_warmup_seconds": cpu_warmup_seconds,
            "hybrid_warmup_seconds": hybrid_warmup_seconds,
            "cpu_packed": _summary(
                cpu_samples,
                length,
                args.generation_tokens,
                cpu_utilization=cpu_utilization,
                profiles=cpu_profiles,
                native_backend=_native_profile_capabilities(model)[0],
                validation_profiled=_native_profile_capabilities(model)[1],
            )
            | _weight_traffic(
                model,
                length + max(args.generation_tokens - 1, 0),
                statistics.median(
                    sample["packed_kernel_seconds"] for sample in cpu_profiles
                )
                if cpu_profiles
                else None,
            ),
            "cpu_packed_teacher_forced": _teacher_summary(
                cpu_teacher,
                native_backend=_native_profile_capabilities(model)[0],
                validation_profiled=_native_profile_capabilities(model)[1],
            ),
            "gpu_prefill_cpu_decode": _summary(
                hybrid_samples,
                length,
                args.generation_tokens,
                cpu_utilization=hybrid_utilization,
                profiles=hybrid_profiles,
                native_backend=_native_profile_capabilities(model)[0],
                validation_profiled=_native_profile_capabilities(model)[1],
            )
            | _weight_traffic(
                model,
                max(args.generation_tokens - 1, 0),
                statistics.median(
                    sample["packed_kernel_seconds"] for sample in hybrid_profiles
                )
                if hybrid_profiles
                else None,
            ),
            "hybrid_teacher_forced": _teacher_summary(
                hybrid_teacher,
                native_backend=_native_profile_capabilities(model)[0],
                validation_profiled=_native_profile_capabilities(model)[1],
            ),
            "hybrid_memory_and_transfer": case_metrics,
        }
        results.append(result)
        hybrid_by_length[length] = result

    gpu_reference_load_seconds = None
    if args.include_gpu_reference:
        model.release_prefill_model()
        started = time.perf_counter()
        gpu_model = load_bitnet(args.model, device=device, backend="reference")
        gpu_reference_load_seconds = time.perf_counter() - started
        for length, tokens in prompts:
            gpu_tokens = tokens.to(device)
            _run(gpu_model, gpu_tokens, args.generation_tokens, InferenceSession)
            samples = [
                _run(gpu_model, gpu_tokens, args.generation_tokens, InferenceSession)
                for _ in range(args.samples)
            ]
            hybrid_by_length[length]["gpu_reference"] = _summary(
                samples, length, args.generation_tokens
            )
        del gpu_model

    payload = {
        "model": str(args.model),
        "prefill_device": str(device),
        "decode_backend": args.decode_backend,
        "native_instrumentation": (
            "enabled-diagnostic" if args.profile_native else "disabled"
        ),
        "threads": args.threads,
        "effective_cpu_affinity": effective_cpus,
        "cpu_topology": cpu_topology(),
        "cpu_model_load_seconds": cpu_load_seconds,
        "gpu_model_preparation_seconds": gpu_prepare_seconds,
        "gpu_reference_model_load_seconds": gpu_reference_load_seconds,
        "peak_process_ram_bytes": _peak_ram_bytes(),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"output": str(args.output), "cases": len(results)}), file=sys.stderr
    )


if __name__ == "__main__":
    main()
