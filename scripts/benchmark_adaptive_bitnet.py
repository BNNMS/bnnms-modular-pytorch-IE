"""Maintainer-only, bounded CPU checkpoint comparison of AVX2 and adaptive mode.

Prompt lengths describe synthetic text construction, not tokenizer guarantees.
Actual token counts, plans and timings remain in each run report.
No GPU placement, checkpoint download, or performance assertion is performed here.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from resumable_cases import run_resumable_cases

ROOT = Path(__file__).resolve().parents[1]


def build_cases(args):
    """Build matched, interleaved isolated CLI cases without importing torch."""
    cases = []
    for length in args.prompt_lengths:
        prompt = "Hello" + " banana" * (length - 1)
        for sample in range(1, args.samples + 1):
            for backend in ("packed-avx2-threaded", "adaptive"):
                detail = {
                    "backend": backend,
                    "prompt_tokens_requested": length,
                    "generation_tokens": args.generation_tokens,
                    "native_threads": args.native_threads
                    if backend != "adaptive"
                    else None,
                    "torch_threads": args.torch_threads
                    if backend != "adaptive"
                    else None,
                    "sample": sample,
                    "samples": args.samples,
                }

                def command(output, backend=backend, prompt=prompt):
                    values = [
                        sys.executable,
                        str(ROOT / "scripts/run_bitnet.py"),
                        "--model",
                        str(args.model.resolve()),
                        "--prompt",
                        prompt,
                        "--max-new-tokens",
                        str(args.generation_tokens),
                        "--device",
                        "cpu",
                        "--json",
                        "--benchmark-result-json",
                        str(output.resolve()),
                    ]
                    if backend == "adaptive":
                        values.extend(
                            [
                                "--adaptive-execution",
                                "on",
                                "--hardware-profile",
                                "auto",
                                "--hardware-profile-dir",
                                str(args.hardware_profile_dir.resolve()),
                                "--hardware-profile-budget",
                                str(args.hardware_profile_budget),
                            ]
                        )
                    else:
                        values.extend(
                            [
                                "--adaptive-execution",
                                "off",
                                "--hardware-profile",
                                "off",
                                "--backend",
                                backend,
                                "--native-threads",
                                str(args.native_threads),
                                "--torch-threads",
                                str(args.torch_threads),
                                "--torch-interop-threads",
                                str(args.torch_interop_threads),
                            ]
                        )
                    if args.cpu_affinity:
                        values.extend(["--cpu-affinity", args.cpu_affinity])
                    return values

                cases.append(
                    {
                        "id": json.dumps(detail, sort_keys=True),
                        "detail": detail,
                        "command": command,
                    }
                )
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--hardware-profile-dir", type=Path, required=True)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--torch-interop-threads", type=int, default=1)
    parser.add_argument("--cpu-affinity")
    parser.add_argument(
        "--prompt-lengths",
        nargs="+",
        type=int,
        default=[8, 32],
        help="Synthetic text lengths, actual token counts are reported by the worker",
    )
    parser.add_argument("--generation-tokens", type=int, default=4)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--hardware-profile-budget", type=float, default=2.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resumable",
        action="store_true",
        help="Explicitly start a persisted run (the default)",
    )
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--case-timeout", type=float, default=180)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--json", action="store_true", help="Emit the saved report on stdout"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show full harness error diagnostics"
    )
    args = parser.parse_args(argv)
    for key in (
        "native_threads",
        "torch_threads",
        "torch_interop_threads",
        "generation_tokens",
        "samples",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not args.prompt_lengths or any(length < 1 for length in args.prompt_lengths):
        parser.error("--prompt-lengths must be positive")
    if len(set(args.prompt_lengths)) != len(args.prompt_lengths):
        parser.error("--prompt-lengths must not contain duplicates")
    if not math.isfinite(args.case_timeout) or args.case_timeout <= 0:
        parser.error("--case-timeout must be finite and positive")
    if (
        not math.isfinite(args.hardware_profile_budget)
        or args.hardware_profile_budget < 0
    ):
        parser.error("--hardware-profile-budget must be finite and nonnegative")
    configuration = {
        key: value
        for key, value in vars(args).items()
        if key not in {"output", "resume", "resumable", "case_timeout", "json", "debug"}
    }
    configuration["model"] = args.model.resolve()
    configuration["hardware_profile_dir"] = args.hardware_profile_dir.resolve()
    try:
        run_resumable_cases(
            root=ROOT,
            entrypoint=Path(__file__),
            output=args.output.resolve(),
            output_field="results",
            cases=build_cases(args),
            configuration=configuration,
            resume=args.resume,
            case_timeout=args.case_timeout,
        )
        report = json.loads(args.output.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        if args.debug:
            raise
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, sort_keys=True))
    statuses = report["qualification"]["case_status"].values()
    return 0 if all(row["status"] == "completed" for row in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
