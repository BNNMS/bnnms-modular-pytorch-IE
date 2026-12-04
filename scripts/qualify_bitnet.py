"""Compare the native engine with pinned Transformers on one short CPU prompt."""

import argparse
import json
import sys
from pathlib import Path

import torch

from bananamilkshakes.core.bitnet import ARCHITECTURE, load_bitnet
from bananamilkshakes.runtime.cli_reporting import (
    add_output_mode_arguments,
    emit,
    output_mode,
)
from bananamilkshakes.runtime.inference import InferenceSession
from bananamilkshakes.runtime.parity import compare_logits


def metrics(actual, expected):
    result = compare_logits(actual, expected)
    actual_top = actual.topk(min(5, actual.shape[-1]), dim=-1).indices
    expected_top = expected.topk(min(5, expected.shape[-1]), dim=-1).indices
    top5 = (actual_top.unsqueeze(-1) == expected_top.unsqueeze(-2)).any(dim=-1).sum(
        dim=-1
    ).float().mean() / actual_top.shape[-1]
    absolute = (actual.detach().double() - expected.detach().double()).abs()
    expected_abs = expected.detach().double().abs()
    mask = expected_abs >= 0.01
    relative = absolute[mask] / expected_abs[mask] if mask.any() else None
    return {
        "max_absolute_error": result.max_absolute_error,
        "mean_absolute_error": result.mean_absolute_error,
        "max_relative_error": result.max_relative_error,
        "mean_relative_error": float(relative.mean()) if relative is not None else None,
        "argmax_agreement": result.argmax_agreement,
        "top5_agreement": float(top5),
    }


def check(actual, expected, label, backend, *, debug=False):
    result = metrics(actual, expected)
    if debug:
        print(f"{label}: {json.dumps(result, sort_keys=True)}", file=sys.stderr)
    tolerance = (2e-2, 2e-2) if backend == "reference" else (2.0, 2e-2)
    torch.testing.assert_close(actual, expected, atol=tolerance[0], rtol=tolerance[1])
    if result["argmax_agreement"] != 1.0:
        raise RuntimeError(f"{label}: greedy token IDs differ")
    return result


def tensor_error(actual, expected):
    actual = actual.detach().float()
    expected = expected.detach().float()
    if actual.shape != expected.shape:
        raise ValueError(
            f"Intermediate reference shape mismatch: {actual.shape} != {expected.shape}"
        )
    error = (actual - expected).abs()
    mask = expected.abs() >= 0.01
    relative = error[mask] / expected.abs()[mask] if mask.any() else None
    return {
        "max_absolute_error": float(error.max()),
        "mean_absolute_error": float(error.mean()),
        "max_relative_error": float((error[mask] / expected.abs()[mask]).max())
        if mask.any()
        else None,
        "mean_relative_error": float(relative.mean()) if relative is not None else None,
    }


def _capture_output(target, key, *, tuple_output=False):
    def capture(_module, _inputs, output):
        value = (
            output[0] if tuple_output and isinstance(output, (tuple, list)) else output
        )
        target[key] = value.detach()

    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=("Hello.", "Give one short fact about the Moon."),
        help="Deterministic user prompts to compare",
    )
    parser.add_argument("--generation-tokens", nargs="+", type=int, default=(1, 3))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resumable", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-timeout", type=float)
    add_output_mode_arguments(parser)
    parser.add_argument(
        "--backend",
        choices=(
            "reference",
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
            "auto",
        ),
        default="reference",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive")
    if any(count < 1 for count in args.generation_tokens):
        parser.error("Generation lengths must be positive")
    if args.resumable or args.resume or args.case_timeout is not None:
        from resumable_cases import run_resumable_cases

        output_path = args.output or Path("bitnet-reference-qualification.json")
        cases = []
        for prompt in args.prompts:
            for generation_tokens in args.generation_tokens:
                detail = {
                    "backend": args.backend,
                    "prompt_tokens": prompt,
                    "native_threads": args.threads,
                    "torch_threads": args.threads,
                    "samples": 1,
                    "generation_tokens": generation_tokens,
                }
                case_id = json.dumps(detail, sort_keys=True)

                def command(output, prompt=prompt, generation_tokens=generation_tokens):
                    return [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--model",
                        str(args.model),
                        "--threads",
                        str(args.threads),
                        "--prompts",
                        prompt,
                        "--generation-tokens",
                        str(generation_tokens),
                        "--backend",
                        args.backend,
                        "--output",
                        str(output),
                    ]

                cases.append({"id": case_id, "detail": detail, "command": command})
        try:
            run_resumable_cases(
                root=Path(__file__).resolve().parents[1],
                entrypoint=__file__,
                output=output_path,
                output_field="qualifications",
                cases=cases,
                configuration={
                    "model": args.model,
                    "backend": args.backend,
                    "threads": args.threads,
                    "prompts": args.prompts,
                    "generation_tokens": args.generation_tokens,
                },
                resume=args.resume,
                case_timeout=args.case_timeout,
            )
        except ValueError as error:
            parser.error(str(error))
        if args.debug or args.json:
            emit(
                json.loads(output_path.read_text(encoding="utf-8")),
                mode=output_mode(args),
            )
        return
    try:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            'Install the optional reference/tokenizer tools with `python -m pip install -e ".[bitnet]"`'
        ) from error
    if transformers.__version__ != "5.25.0.dev0":
        raise SystemExit(
            "Reference qualification needs the pinned project Transformers revision"
        )

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    reference = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    model = load_bitnet(args.model, device="cpu", backend=args.backend)
    if model.architecture != ARCHITECTURE:
        raise RuntimeError("Loader returned an unexpected BitNet architecture")
    reports = []
    with torch.inference_mode():
        for prompt in args.prompts:
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )["input_ids"]
            for generation_tokens in args.generation_tokens:
                engine_layers = {}
                reference_layers = {}
                engine_projections = {}
                handles = []
                ref_modules = dict(reference.named_modules())
                for index, layer in enumerate(model.layers):
                    ref_layer = ref_modules.get(f"model.layers.{index}")
                    if ref_layer is None:
                        raise RuntimeError(
                            f"Pinned reference is missing decoder layer {index}"
                        )
                    handles.append(
                        layer.register_forward_hook(
                            _capture_output(
                                engine_layers, str(index), tuple_output=True
                            )
                        )
                    )
                    handles.append(
                        ref_layer.register_forward_hook(
                            _capture_output(
                                reference_layers, str(index), tuple_output=True
                            )
                        )
                    )
                ref_projections = {}
                for name, module in model.named_modules():
                    if module.__class__.__name__ != "BitLinear":
                        continue
                    ref_module = ref_modules.get("model." + name)
                    if ref_module is None:
                        continue
                    handles.append(
                        module.register_forward_hook(
                            _capture_output(engine_projections, name)
                        )
                    )
                    handles.append(
                        ref_module.register_forward_hook(
                            _capture_output(ref_projections, name)
                        )
                    )
                try:
                    actual = model(tokens)
                    expected = reference(
                        input_ids=tokens, use_cache=True, output_hidden_states=True
                    )
                finally:
                    for handle in handles:
                        handle.remove()
                prefix_metrics = check(
                    actual,
                    expected.logits,
                    f"full-prefix {prompt!r}",
                    args.backend,
                    debug=args.debug,
                )
                layer_metrics = {
                    str(index): tensor_error(
                        engine_layers[str(index)], reference_layers[str(index)]
                    )
                    for index in range(len(model.layers))
                }
                projection_metrics = {
                    name: tensor_error(engine_projections[name], ref_projections[name])
                    for name in engine_projections.keys() & ref_projections.keys()
                }
                session = InferenceSession(model)
                try:
                    actual_step = session.prefill(tokens)
                    reference_step = expected
                    reference_tokens = []
                    candidate_tokens = []
                    decode_metrics = []
                    for step in range(generation_tokens):
                        reference_token = reference_step.logits[:, -1].argmax(
                            dim=-1, keepdim=True
                        )
                        actual_token = actual_step[:, -1].argmax(dim=-1, keepdim=True)
                        reference_tokens.append(int(reference_token))
                        candidate_tokens.append(int(actual_token))
                        if not torch.equal(reference_token, actual_token):
                            raise RuntimeError(
                                f"Greedy token diverged at generation step {step + 1}"
                            )
                        if step + 1 < generation_tokens:
                            reference_step = reference(
                                input_ids=reference_token,
                                cache=reference_step.cache,
                                use_cache=True,
                            )
                            actual_step = session.decode(actual_token)
                            decode_metrics.append(
                                check(
                                    actual_step,
                                    reference_step.logits,
                                    f"cached decode {step + 1} {prompt!r}",
                                    args.backend,
                                    debug=args.debug,
                                )
                            )
                finally:
                    session.close()
                reports.append(
                    {
                        "prompt": prompt,
                        "prompt_token_count": int(tokens.size(1)),
                        "generation_length": generation_tokens,
                        "full_prefix_metrics": prefix_metrics,
                        "per_layer_errors": layer_metrics,
                        "per_projection_errors": projection_metrics,
                        "cached_decode_metrics": decode_metrics,
                        "reference_tokens": reference_tokens,
                        "candidate_tokens": candidate_tokens,
                        "greedy_match": reference_tokens == candidate_tokens,
                        "first_divergent_token": None,
                    }
                )
    report = {
        "architecture": model.architecture,
        "selected_backend": model.execution_backend_name,
        "reference": "Transformers eager attention, pinned revision d21298b52471723a64d23b607bcf586783b73c6f",
        "qualifications": reports,
        "all_greedy_tokens_match": all(r["greedy_match"] for r in reports),
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    emit(
        report,
        mode=output_mode(args),
        lines=[
            (
                f"Qualification: {'PASS' if report['all_greedy_tokens_match'] else 'DIVERGED'}; "
                f"{len(reports)} case(s); backend={report['selected_backend']}."
            )
        ],
    )


if __name__ == "__main__":
    main()
