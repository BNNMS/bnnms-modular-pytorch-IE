"""Compare BitNet placement modes on one pinned local checkpoint."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from bitnet_threads import configure_torch_threads
from cpu_affinity import apply_cpu_affinity
from verify_rocm import select_device

from bananamilkshakes.core.bitnet import load_bitnet
from bananamilkshakes.runtime.cli_reporting import (
    add_output_mode_arguments,
    emit,
    output_mode,
)
from bananamilkshakes.runtime.inference import InferenceSession


def _cache_info(cache):
    return [
        [
            {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "stride": list(tensor.stride()),
                "contiguous": tensor.is_contiguous(),
                "storage_offset": tensor.storage_offset(),
                "storage_bytes": tensor.untyped_storage().nbytes(),
            }
            for tensor in layer
        ]
        for layer in cache
    ]


def _tensor_metrics(actual, expected):
    actual, expected = actual.detach().float().cpu(), expected.detach().float().cpu()
    if actual.shape != expected.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    error = (actual - expected).abs()
    magnitude = expected.abs()
    relative_mask = magnitude >= 0.01
    relative = error[relative_mask] / magnitude[relative_mask]
    topk = min(5, actual.shape[-1])
    top_actual = actual.topk(topk, dim=-1).indices
    top_expected = expected.topk(topk, dim=-1).indices
    overlap = (
        (top_actual.unsqueeze(-1) == top_expected.unsqueeze(-2)).any(-1).float().mean()
    )
    return {
        "shape_match": True,
        "max_absolute_error": float(error.max()),
        "mean_absolute_error": float(error.mean()),
        "max_relative_error_for_abs_reference_ge_0_01": float(relative.max())
        if relative.numel()
        else None,
        "mean_relative_error_for_abs_reference_ge_0_01": float(relative.mean())
        if relative.numel()
        else None,
        "relative_error_excluded_values": int((~relative_mask).sum()),
        "top1_agreement": float(
            (actual.argmax(-1) == expected.argmax(-1)).float().mean()
        ),
        "top5_overlap_fraction": float(overlap),
    }


def _evaluate(model, tokens, continuation, *, device):
    tokens = tokens.to(device)
    forced = continuation.to(device)
    session = InferenceSession(model)
    try:
        prefill = session.prefill(tokens)
        scores = [prefill.detach().cpu()]
        for index in range(forced.size(1)):
            scores.append(session.decode(forced[:, index : index + 1]).detach().cpu())
        cache = tuple(
            tuple(t.detach().cpu().clone() for t in layer) for layer in session._cache
        )
    finally:
        session.close()

    generated_session = InferenceSession(model)
    try:
        generated = generated_session.generate(tokens, forced.size(1))
    finally:
        generated_session.close()

    full_last, full_cache = model.forward_with_kv(tokens)
    transfer_before = model.hybrid_statistics()
    final_only, final_cache = model.forward_with_kv_last(tokens)
    transfer_after = model.hybrid_statistics()
    final_only_metrics = _tensor_metrics(final_only, full_last[:, -1:, :])
    final_cache_equal = all(
        torch.equal(a.cpu(), b.cpu())
        for left, right in zip(full_cache, final_cache, strict=True)
        for a, b in zip(left, right, strict=True)
    )
    hybrid_metrics = model.hybrid_statistics()
    return {
        "scores": torch.cat(scores, dim=1),
        "cache": cache,
        "cache_layout": _cache_info(cache),
        "generated_ids": generated.detach().cpu()[:, tokens.size(1) :],
        "final_position_only": {
            **final_only_metrics,
            "cache_equal_to_full_prefill": final_cache_equal,
            "gpu_cache_layout": hybrid_metrics.get("gpu_kv_cache_layout", []),
            "cpu_cache_layout": hybrid_metrics.get("cpu_kv_cache_layout", []),
            "logits_transfer_bytes": transfer_after.get(
                "prefill_logits_transfer_bytes", 0
            )
            - transfer_before.get("prefill_logits_transfer_bytes", 0),
            "logits_transfer_seconds": transfer_after.get(
                "prefill_logits_transfer_seconds", 0.0
            )
            - transfer_before.get("prefill_logits_transfer_seconds", 0.0),
        },
    }


def _compare(candidate, reference, *, native=False):
    scores = _tensor_metrics(candidate["scores"], reference["scores"])
    cache_parts = [
        _tensor_metrics(actual, expected)
        for actual_layer, expected_layer in zip(
            candidate["cache"], reference["cache"], strict=True
        )
        for actual, expected in zip(actual_layer, expected_layer, strict=True)
    ]
    errors = [part["max_absolute_error"] for part in cache_parts]
    cache_error = {
        "max_absolute_error": max(errors, default=0.0),
        "mean_of_tensor_mean_absolute_errors": sum(
            part["mean_absolute_error"] for part in cache_parts
        )
        / max(len(cache_parts), 1),
        "metadata_equal": candidate["cache_layout"] == reference["cache_layout"],
        "actual_layout": candidate["cache_layout"],
        "reference_layout": reference["cache_layout"],
    }
    same_greedy = torch.equal(candidate["generated_ids"], reference["generated_ids"])
    result = {
        "logits": scores,
        "cache": cache_error,
        "greedy_sequence_agreement": same_greedy,
        "first_divergent_generated_token": next(
            (
                index
                for index, (actual, expected) in enumerate(
                    zip(
                        candidate["generated_ids"].flatten().tolist(),
                        reference["generated_ids"].flatten().tolist(),
                    ),
                    start=1,
                )
                if actual != expected
            ),
            None,
        ),
    }
    if native:
        result["within_existing_native_tolerance"] = bool(
            torch.allclose(
                candidate["scores"], reference["scores"], atol=2.0, rtol=0.02
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--gpu-device", choices=("cuda", "rocm"))
    parser.add_argument(
        "--prompts", nargs="+", default=["Hello.", "A short fact about the Moon."]
    )
    parser.add_argument("--context-lengths", nargs="+", type=int, default=[8, 32, 128])
    parser.add_argument("--generation-tokens", type=int, default=4)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument(
        "--cpu-backends",
        nargs="+",
        default=["packed-avx2-threaded"],
        choices=(
            "packed-scalar",
            "packed-avx2",
            "packed-avx2-tiled",
            "packed-avx2-threaded",
            "packed-avx512",
            "packed-avx512-threaded",
            "packed-lut-scalar",
            "packed-lut-threaded",
            "packed-lut-shared",
            "packed-lut-shared-threaded",
            "packed-lut-preindexed",
            "packed-lut-preindexed-threaded",
        ),
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--torch-interop-threads", type=int, default=1)
    parser.add_argument("--cpu-affinity")
    parser.add_argument(
        "--output", type=Path, default=Path("bitnet-placement-qualification.json")
    )
    parser.add_argument("--resumable", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-timeout", type=float)
    add_output_mode_arguments(parser)
    args = parser.parse_args()
    if (
        not args.model.exists()
        or args.generation_tokens < 1
        or any(n < 1 for n in args.context_lengths)
    ):
        parser.error(
            "The local model must exist and generation/context lengths must be positive"
        )
    if (
        args.native_threads < 1
        or args.torch_threads < 1
        or args.torch_interop_threads < 1
    ):
        parser.error("Thread counts must be positive")

    try:
        effective_cpus = apply_cpu_affinity(args.cpu_affinity)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    if max(args.native_threads, args.torch_threads) > len(effective_cpus):
        parser.error("Thread counts exceed the effective CPU affinity")

    if args.resumable or args.resume or args.case_timeout is not None:
        from resumable_cases import run_resumable_cases

        cases = []
        for prompt in args.prompts:
            for length in args.context_lengths:
                for backend in args.cpu_backends:
                    detail = {
                        "backend": backend,
                        "prompt_tokens": length,
                        "native_threads": args.native_threads,
                        "torch_threads": args.torch_threads,
                        "samples": 1,
                        "prompt": prompt,
                    }
                    case_id = json.dumps(detail, sort_keys=True)

                    def command(output, detail=detail):
                        values = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--model",
                            str(args.model),
                            "--prompts",
                            detail["prompt"],
                            "--context-lengths",
                            str(detail["prompt_tokens"]),
                            "--generation-tokens",
                            str(args.generation_tokens),
                            "--native-threads",
                            str(args.native_threads),
                            "--torch-threads",
                            str(args.torch_threads),
                            "--torch-interop-threads",
                            str(args.torch_interop_threads),
                            "--cpu-backends",
                            detail["backend"],
                            "--output",
                            str(output),
                        ]
                        if args.gpu_device:
                            values.extend(("--gpu-device", args.gpu_device))
                        if args.cpu_affinity:
                            values.extend(("--cpu-affinity", args.cpu_affinity))
                        return values

                    cases.append({"id": case_id, "detail": detail, "command": command})
        config = {
            key: value
            for key, value in vars(args).items()
            if key
            not in {"output", "resumable", "resume", "case_timeout", "debug", "json"}
        }
        try:
            run_resumable_cases(
                root=Path(__file__).resolve().parents[1],
                entrypoint=__file__,
                output=args.output,
                output_field="reports",
                cases=cases,
                configuration=config,
                resume=args.resume,
                case_timeout=args.case_timeout,
            )
        except ValueError as error:
            parser.error(str(error))
        if args.debug or args.json:
            emit(
                json.loads(args.output.read_text(encoding="utf-8")),
                mode=output_mode(args),
            )
        return

    configure_torch_threads(torch, args.torch_threads, args.torch_interop_threads)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.clean_up_tokenization_spaces = False
    device = select_device(args.gpu_device) if args.gpu_device else None
    model = load_bitnet(args.model, device="cpu", backend="reference")
    prompts = []
    for prompt in args.prompts:
        for length in args.context_lengths:
            text = (prompt + " ") * length
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )["input_ids"][:, :length].contiguous()
            if (
                tokens.size(1) != length
                or length + args.generation_tokens > model.config.max_seq_len
            ):
                parser.error(
                    f"Could not construct context length {length} within model limits"
                )
            prompts.append((prompt, length, tokens))

    reports = []
    for prompt, length, tokens in prompts:
        model.set_execution_backend("reference")
        reference_greedy = InferenceSession(model)
        try:
            sequence = reference_greedy.generate(tokens, args.generation_tokens)
            continuation = sequence[:, tokens.size(1) :]
        finally:
            reference_greedy.close()
        baseline = _evaluate(model, tokens, continuation, device=torch.device("cpu"))
        modes = {"cpu_reference": baseline}

        for backend in args.cpu_backends:
            model.set_execution_backend(backend, threads=args.native_threads)
            modes[f"cpu_{backend.replace('-', '_')}"] = _evaluate(
                model, tokens, continuation, device=torch.device("cpu")
            )
        model.set_execution_backend("reference")

        if device is not None:
            gpu_model = load_bitnet(args.model, device=device, backend="reference")
            modes["gpu_reference"] = _evaluate(
                gpu_model, tokens, continuation, device=device
            )
            del gpu_model
            gc.collect()

            model.configure_hybrid(
                prefill_device=device,
                decode_backend="reference",
                threads=args.native_threads,
            )
            modes["hybrid_gpu_prefill_cpu_reference_decode"] = _evaluate(
                model, tokens, continuation, device=torch.device("cpu")
            )
            for backend in args.cpu_backends:
                if backend.startswith(("packed-avx512", "packed-lut")):
                    model.set_execution_backend(backend, threads=args.native_threads)
                    modes[
                        f"hybrid_gpu_prefill_cpu_{backend.replace('-', '_')}_decode"
                    ] = _evaluate(
                        model, tokens, continuation, device=torch.device("cpu")
                    )
            model.disable_hybrid()
            model.set_execution_backend("reference")

        comparisons = {}
        for name, result in modes.items():
            if name != "cpu_reference":
                comparisons[name] = _compare(result, baseline, native="packed" in name)
        hybrid_reference = modes.get("hybrid_gpu_prefill_cpu_reference_decode")
        if hybrid_reference is not None:
            for name, result in modes.items():
                if name.startswith("hybrid_gpu_prefill_cpu_packed_"):
                    comparisons[f"{name}_vs_hybrid_reference_decode"] = _compare(
                        result, hybrid_reference, native=True
                    )
        reports.append(
            {
                "prompt": prompt,
                "context_tokens": length,
                "continuation_token_ids": continuation.flatten().tolist(),
                "modes": {
                    name: {
                        "cache_layout": result["cache_layout"],
                        "final_position_only": result["final_position_only"],
                    }
                    for name, result in modes.items()
                },
                "comparisons_to_cpu_reference": comparisons,
            }
        )

    report = {
        "model": str(args.model),
        "gpu_device_requested": args.gpu_device,
        "gpu_qualification_status": "not_run; pass --gpu-device cuda|rocm"
        if device is None
        else "executed",
        "native_threads": args.native_threads,
        "cpu_backends": args.cpu_backends,
        "effective_cpu_affinity": effective_cpus,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "relative_error_floor": 0.01,
        "native_tolerance": {"atol": 2.0, "rtol": 0.02},
        "reports": reports,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = (
        f"Placement qualification saved to {args.output}; {len(reports)} case(s); "
        f"GPU {report['gpu_qualification_status']}."
    )
    emit(report, mode=output_mode(args), lines=[summary])


if __name__ == "__main__":
    main()
