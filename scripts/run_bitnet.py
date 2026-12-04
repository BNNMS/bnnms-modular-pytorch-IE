"""Run the pinned BitNet checkpoint with incremental output and timing stats."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

try:
    from bitnet_threads import configure_torch_threads, resolve_thread_counts
    from cpu_affinity import apply_cpu_affinity, cpu_topology, native_worker_affinities
except ImportError:
    from scripts.bitnet_threads import configure_torch_threads, resolve_thread_counts
    from scripts.cpu_affinity import (
        apply_cpu_affinity,
        cpu_topology,
        native_worker_affinities,
    )

_process_start = perf_counter()


def _planner_lines(result):
    status = result.get("status")
    configuration = result.get("configuration") or {}
    if status == "optimized":
        if result.get("compatible_plans_reused", 0):
            lines = ["[Planner] Optimized execution plan loaded."]
        else:
            lines = ["[Planner] Execution plan optimized."]
        lines.append(
            "[Planner] Selected "
            f"{configuration.get('backend')} (native={configuration.get('native_threads')}, "
            f"torch={configuration.get('torch_threads')})."
        )
        return lines
    if status == "baseline_retained":
        return ["[Planner] Baseline retained: no meaningful improvement."]
    if status == "runtime_rejected":
        return [
            "[Planner] Saved configuration rejected by runtime. Using existing backend."
        ]
    coverage = result.get("coverage") or {}
    reason = (result.get("decision_reason") or "").replace("_", " ")
    detail = f" ({reason})" if reason else ""
    if coverage.get("required"):
        line = (
            f"[Planner] Insufficient measurements: {coverage.get('completed', 0)}/"
            f"{coverage['required']} completed{detail}. Using existing backend."
        )
        return [line]
    return [
        "[Planner] Insufficient measurements" + detail + ". Using existing backend."
    ]


def _resolve_placement(args):
    requested = any(
        (
            args.prefill_device is not None,
            args.decode_device is not None,
            args.prefill_backend is not None,
            args.decode_backend is not None,
            args.release_prefill_model_after_prefill,
        )
    )
    if not requested:
        return None
    prefill_device = args.prefill_device or args.device
    decode_device = args.decode_device or args.device
    default_backend = args.backend or "reference"
    prefill_backend = args.prefill_backend or default_backend
    decode_backend = args.decode_backend or default_backend
    if prefill_device in {"cuda", "rocm"} and decode_device == "cpu":
        if prefill_backend != "reference":
            raise ValueError(
                "GPU BitNet prefill currently requires the reference backend"
            )
        return {
            "hybrid": True,
            "prefill_device": prefill_device,
            "decode_device": "cpu",
            "prefill_backend": prefill_backend,
            "decode_backend": decode_backend,
            "release_prefill_model_after_prefill": args.release_prefill_model_after_prefill,
        }
    if prefill_device == decode_device and prefill_backend == decode_backend:
        if args.release_prefill_model_after_prefill:
            raise ValueError("GPU replica release is only valid for hybrid placement")
        return {
            "hybrid": False,
            "prefill_device": prefill_device,
            "decode_device": decode_device,
            "prefill_backend": prefill_backend,
            "decode_backend": decode_backend,
        }
    raise ValueError(
        "Supported placement is one device/backend for both phases, or CUDA/ROCm reference prefill with CPU decode"
    )


def _peak_ram_bytes():
    try:
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (ImportError, AttributeError):
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return int(counters.PeakWorkingSetSize)
        except (AttributeError, OSError):
            pass
        return None


def _decode_update(tokenizer, token_ids, emitted):
    decoded = tokenizer.decode(
        token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    stable = decoded.removesuffix("\ufffd")
    return (
        (stable[len(emitted) :], stable)
        if stable.startswith(emitted)
        else ("", emitted)
    )


def _final_decode(tokenizer, token_ids):
    return tokenizer.decode(
        token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).removesuffix("\ufffd")


def _until_eos(tokens, eos_ids):
    for token in tokens:
        yield token
        if int(token[0, 0]) in eos_ids:
            break


def _write_stats(stats, path):
    with open(path, "w", encoding="utf-8") as output:
        json.dump(stats, output, indent=2, sort_keys=True)
        output.write("\n")


def _hardware_profile_jobs(root, hardware, available_cpus, explicit=()):
    sources = {
        "packed-scalar": [root / "native/bitnet_packed_scalar.cpp"],
        "packed-avx2": [
            root / "native/bitnet_packed_scalar.cpp",
            root / "native/bitnet_packed_avx2.cpp",
        ],
        "packed-avx2-threaded": [
            root / "native/bitnet_packed_scalar.cpp",
            root / "native/bitnet_packed_avx2_tiled.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
        "packed-avx2-int32": [
            root / "native/bitnet_packed_scalar.cpp",
            root / "native/bitnet_packed_avx2_int32.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
        "packed-avx2-int32-threaded": [
            root / "native/bitnet_packed_scalar.cpp",
            root / "native/bitnet_packed_avx2_int32.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
        "packed-avx512-threaded": [
            root / "native/bitnet_packed_scalar.cpp",
            root / "native/bitnet_packed_avx512_vnni.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
        "packed-lut-threaded": [
            root / "native/bitnet_packed_lut.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
        "packed-lut-shared-threaded": [
            root / "native/bitnet_packed_lut_shared.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
        "packed-lut-preindexed-threaded": [
            root / "native/bitnet_packed_lut_shared.cpp",
            root / "native/bitnet_thread_pool.hpp",
        ],
    }
    candidates = list(dict.fromkeys(explicit)) if explicit else ["packed-scalar"]
    if not explicit and "avx2" in (hardware.get("cpu", {}).get("runtime_isa") or []):
        candidates.append("packed-avx2-threaded")
    jobs = []
    for backend in candidates:
        digest = hashlib.sha256()
        for path in sources[backend]:
            try:
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
            except OSError:
                continue
        workers = (
            min(4, max(1, len(available_cpus))) if backend.endswith("threaded") else 1
        )
        jobs.append(
            {
                "key": f"bitnet:{backend}:1x256x128:v1",
                "dependencies": {
                    "kernel_fingerprint": digest.hexdigest(),
                    **(
                        {
                            "cpu_environment_fingerprint": hardware[
                                "cpu_environment_fingerprint"
                            ]
                        }
                        if backend.endswith("threaded")
                        else {}
                    ),
                },
                "command": lambda budget, backend=backend, workers=workers: [
                    sys.executable,
                    str(root / "scripts/hardware_profile_worker.py"),
                    "--backend",
                    backend,
                    "--threads",
                    str(workers),
                    "--budget",
                    str(budget),
                ],
            }
        )
    return jobs


def _execution_backend(model):
    return next(
        (
            module.execution_backend
            for module in model.modules()
            if hasattr(module, "execution_backend")
            and module.execution_backend is not None
        ),
        None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Legacy alias for both --native-threads and --torch-threads",
    )
    parser.add_argument("--native-threads", type=int)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--torch-interop-threads", type=int)
    parser.add_argument(
        "--cpu-affinity", help="Restrict execution to logical CPU IDs, e.g. 0-3,8-11"
    )
    parser.add_argument(
        "--list-cpus",
        action="store_true",
        help="List CPUs available to this process and exit",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "rocm"), default="cpu")
    parser.add_argument("--prefill-device", choices=("cpu", "cuda", "rocm"))
    parser.add_argument("--decode-device", choices=("cpu", "cuda", "rocm"))
    parser.add_argument(
        "--backend",
        choices=(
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
            "auto",
        ),
        default=None,
    )
    parser.add_argument(
        "--share-activation-quantization",
        action="store_true",
        help="Opt in to reuse exact fixed-point activations in identical QKV and gate/up projection groups",
    )
    parser.add_argument(
        "--stats-json", help="Write machine-readable timing statistics to this path"
    )
    parser.add_argument(
        "--prefill-backend",
        choices=(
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
            "auto",
        ),
    )
    parser.add_argument(
        "--decode-backend",
        choices=(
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
            "auto",
        ),
    )
    parser.add_argument("--release-prefill-model-after-prefill", action="store_true")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Collect detailed BitLinear and block timings",
    )
    parser.add_argument(
        "--startup-only",
        action="store_true",
        help="Load and tokenize without running the model",
    )
    parser.add_argument("--hardware-profile", choices=("auto", "off"), default="auto")
    parser.add_argument("--hardware-profile-dir", type=Path)
    parser.add_argument("--hardware-profile-budget", type=float, default=2.0)
    parser.add_argument(
        "--hardware-profile-backends",
        nargs="+",
        choices=(
            "packed-scalar",
            "packed-avx2",
            "packed-avx2-threaded",
            "packed-avx512-threaded",
            "packed-lut-threaded",
            "packed-lut-shared-threaded",
            "packed-lut-preindexed-threaded",
        ),
        help="Explicit synthetic profiling candidates; historical experimental kernels are never added automatically",
    )
    parser.add_argument("--reprofile", action="store_true")
    parser.add_argument("--resume-profiling", action="store_true")
    parser.add_argument("--show-hardware-profile", action="store_true")
    parser.add_argument("--adaptive-execution", choices=("off", "on"), default="off")
    parser.add_argument("--show-execution-plan", action="store_true")
    parser.add_argument("--explain-plan", action="store_true")
    parser.add_argument("--plan-architecture")
    parser.add_argument(
        "--planner-prefill-rows",
        type=int,
        default=8,
        help="Synthetic prefill row count for model-free adaptive profiling",
    )
    parser.add_argument(
        "--planner-generation-tokens",
        type=int,
        default=None,
        help="Expected generated token count used to score a session (default: 32 for profiling)",
    )
    parser.add_argument("--benchmark-result-json", help=argparse.SUPPRESS)
    parser.add_argument("--profile-only", action="store_true")
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--debug", action="store_true", help="Write detailed diagnostics to stderr"
    )
    output_mode.add_argument(
        "--json",
        action="store_true",
        help="Write one machine-readable JSON result to stdout",
    )
    args = parser.parse_args()
    if args.hardware_profile_budget < 0:
        parser.error("Hardware profile budget must be nonnegative")
    if args.hardware_profile == "off" and (args.reprofile or args.profile_only):
        parser.error("--reprofile and --profile-only require --hardware-profile auto")
    if args.reprofile and args.resume_profiling:
        parser.error("Use --resume-profiling or --reprofile, not both")
    if args.resume_profiling and not (
        args.profile_only
        and args.adaptive_execution == "on"
        and args.hardware_profile == "auto"
    ):
        parser.error(
            "--resume-profiling requires --profile-only --adaptive-execution on --hardware-profile auto"
        )
    if args.show_hardware_profile and args.profile_only:
        parser.error("Use --show-hardware-profile or --profile-only")
    if (
        sum((args.show_hardware_profile, args.show_execution_plan, args.explain_plan))
        > 1
    ):
        parser.error("Choose one profile or execution-plan inspection command")
    if args.planner_prefill_rows < 1:
        parser.error("--planner-prefill-rows must be positive")
    if (
        args.planner_generation_tokens is not None
        and args.planner_generation_tokens < 0
    ):
        parser.error("--planner-generation-tokens must be nonnegative")
    if args.adaptive_execution == "on" and args.profile_only and not args.model:
        parser.error(
            "Model-free adaptive profiling requires --model to read config.json"
        )
    if (
        args.adaptive_execution == "on"
        and args.profile_only
        and args.hardware_profile == "off"
    ):
        parser.error("Adaptive --profile-only requires --hardware-profile auto")
    try:
        placement = _resolve_placement(args)
    except ValueError as error:
        parser.error(str(error))
    if args.list_cpus:
        from bananamilkshakes.runtime.cli_reporting import emit, output_mode

        topology = cpu_topology()
        ids = topology.get("available_cpus", [])
        lines = [f"Available logical CPUs: {', '.join(map(str, ids)) or 'unknown'}"]
        emit(topology, mode=output_mode(args), lines=lines)
        return
    try:
        effective_cpus = apply_cpu_affinity(args.cpu_affinity)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    try:
        native_threads, torch_threads, torch_interop_threads = resolve_thread_counts(
            args, len(effective_cpus)
        )
    except ValueError as error:
        parser.error(str(error))
    if (
        args.adaptive_execution == "on"
        and args.hardware_profile == "auto"
        and placement is None
        and args.device == "cpu"
        and torch_interop_threads is None
    ):
        torch_interop_threads = 1

    from bananamilkshakes.runtime.cli_reporting import (
        emit,
        hardware_summary_lines,
        profile_run_lines,
    )
    from bananamilkshakes.runtime.cli_reporting import (
        output_mode as _report_mode,
    )
    from bananamilkshakes.runtime.hardware_profile import (
        HardwareProfileManager,
        accelerator_runtime_info,
        software_compatibility,
    )

    profile_result = {"status": "disabled", "subsystem_seconds": 0.0}
    profile_manager = HardwareProfileManager(args.hardware_profile_dir)
    root = Path(__file__).resolve().parents[1]
    selected_device = args.device if placement is None else placement["prefill_device"]
    accelerator_probe = None
    if selected_device in {"cuda", "rocm"}:

        def accelerator_probe():
            import torch

            return accelerator_runtime_info(torch)

    if (
        args.hardware_profile == "auto"
        or args.show_hardware_profile
        or args.show_execution_plan
        or args.explain_plan
    ):
        profile_manager.software = software_compatibility(
            implementation_files=(
                root / "src/bananamilkshakes/core/bitnet.py",
                root / "src/bananamilkshakes/core/bitnet_backend.py",
                root / "src/bananamilkshakes/runtime/hardware_profile.py",
                root / "scripts/hardware_profile_worker.py",
            )
        )
    if args.show_hardware_profile:
        report = profile_manager.show(accelerator_probe=accelerator_probe)
        emit(report, mode=_report_mode(args), lines=hardware_summary_lines(report))
        return
    if args.show_execution_plan or args.explain_plan:
        from bananamilkshakes.runtime.cli_reporting import (
            execution_plan_explanation,
            execution_plan_summary_lines,
        )

        hardware = profile_manager.inspect(accelerator_probe=accelerator_probe)
        plans, plan_status = profile_manager.read_execution_plans()
        current = hardware.get("current", {})
        software = profile_manager.software or software_compatibility(
            implementation_files=(
                root / "src/bananamilkshakes/core/bitnet.py",
                root / "src/bananamilkshakes/core/bitnet_backend.py",
                root / "src/bananamilkshakes/runtime/hardware_profile.py",
                root / "scripts/hardware_profile_worker.py",
            )
        )
        explanation = execution_plan_explanation(
            plans,
            hardware_compatible=hardware.get("compatible"),
            current_dependencies={
                "hardware_fingerprint": current.get("hardware_fingerprint"),
                "cpu_environment_fingerprint": current.get(
                    "cpu_environment_fingerprint"
                ),
                "software_fingerprint": software.get("fingerprint"),
            },
            prompt_rows=args.planner_prefill_rows if args.explain_plan else None,
            generation_tokens=(
                args.planner_generation_tokens
                if args.planner_generation_tokens is not None
                else 32
            )
            if args.explain_plan
            else None,
            architecture=args.plan_architecture,
            include_debug=args.debug,
        )
        explanation["hardware_compatible"] = hardware.get("compatible")
        explanation["plan_storage_status"] = plan_status
        emit(
            explanation,
            mode=_report_mode(args),
            lines=execution_plan_summary_lines(explanation),
        )
        return
    if args.hardware_profile == "auto" and args.adaptive_execution == "off":
        profile_jobs = lambda hardware: (
            _hardware_profile_jobs(
                root, hardware, effective_cpus, args.hardware_profile_backends or ()
            )
            if selected_device == "cpu"
            else []
        )
        profile_result = profile_manager.initialize(
            profile_jobs=profile_jobs,
            budget_seconds=args.hardware_profile_budget,
            force=args.reprofile,
            accelerator_probe=accelerator_probe,
        )
        if not args.profile_only and _report_mode(args) == "human":
            emit(profile_result, lines=profile_run_lines(profile_result))
    elif (
        args.hardware_profile == "auto"
        and args.adaptive_execution == "on"
        and (placement is not None or selected_device != "cpu")
    ):
        profile_result = profile_manager.initialize(
            budget_seconds=args.hardware_profile_budget,
            force=args.reprofile,
            accelerator_probe=accelerator_probe,
        )
        if _report_mode(args) == "human":
            emit(profile_result, lines=profile_run_lines(profile_result))
    elif args.hardware_profile == "off" and _report_mode(args) == "human":
        emit({}, lines=profile_run_lines({"status": "disabled"}))
    if args.profile_only and args.adaptive_execution == "on":
        import torch

        from bananamilkshakes.core.bitnet import BitNetConfig, BitNetModel

        model_path = Path(args.model)
        config_path = model_path / "config.json" if model_path.is_dir() else None
        if config_path is None or not config_path.is_file():
            parser.error(
                "Adaptive --profile-only needs a local model directory containing config.json"
            )
        try:
            config = BitNetConfig.read(config_path)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.planner_prefill_rows > config.max_position_embeddings:
            parser.error("--planner-prefill-rows exceeds the BitNet context limit")
        with torch.device("meta"):
            shape_model = BitNetModel(config)
        try:
            if __package__:
                from .bitnet_planning import profile_jobs as _adaptive_jobs
                from .bitnet_planning import resolve_plans
            else:
                from bitnet_planning import profile_jobs as _adaptive_jobs
                from bitnet_planning import resolve_plans
        except ImportError:
            from scripts.bitnet_planning import profile_jobs as _adaptive_jobs
            from scripts.bitnet_planning import resolve_plans
        profile_result = profile_manager.initialize(
            profile_jobs=lambda hardware: _adaptive_jobs(
                root,
                hardware,
                shape_model,
                args.planner_prefill_rows,
                resume=args.resume_profiling,
            ),
            budget_seconds=args.hardware_profile_budget,
            force=args.reprofile,
        )
        planner_result = resolve_plans(
            profile_manager,
            profile_result,
            shape_model,
            args.planner_prefill_rows,
            generation_tokens=(
                args.planner_generation_tokens
                if args.planner_generation_tokens is not None
                else 32
            ),
        )
        report = {
            "hardware_profile": profile_result,
            "adaptive_execution": planner_result,
        }
        if _report_mode(args) == "human":
            emit(profile_result, lines=profile_run_lines(profile_result))
            emit(
                planner_result,
                lines=_planner_lines(planner_result),
            )
        else:
            emit(report, mode=_report_mode(args))
        return
    if args.profile_only:
        emit(
            profile_result,
            mode=_report_mode(args),
            lines=profile_run_lines(profile_result),
        )
        return
    if not args.model or args.prompt is None:
        parser.error(
            "--model and --prompt are required unless --list-cpus, --show-hardware-profile, --show-execution-plan, or --profile-only is used"
        )
    if args.max_new_tokens < 0:
        parser.error("Token count must be nonnegative")

    import torch

    adaptive_prepared = False
    adaptive_configuration = None
    planner_result = {"status": "disabled"}
    tokenizer = None
    pretokenized_prompt = None
    initial_native_threads = native_threads
    initial_torch_threads = torch_threads
    initial_torch_interop_threads = torch_interop_threads
    if (
        args.adaptive_execution == "on"
        and args.hardware_profile == "auto"
        and placement is None
        and args.device == "cpu"
    ):
        try:
            configure_torch_threads(torch, torch_threads, torch_interop_threads)
        except RuntimeError as error:
            parser.error(str(error))
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise SystemExit(
                'Install BitNet tokenizer support with `python -m pip install -e ".[bitnet]"`'
            ) from error
        from bananamilkshakes.core.bitnet import BitNetConfig, BitNetModel

        model_path = Path(args.model)
        config_path = model_path / "config.json" if model_path.is_dir() else None
        if config_path is None or not config_path.is_file():
            parser.error("Adaptive planning needs a local BitNet model directory")
        try:
            config = BitNetConfig.read(config_path)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        with torch.device("meta"):
            shape_model = BitNetModel(config)
        tokenizer_start = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer_loaded = perf_counter()
        tokenizer.clean_up_tokenization_spaces = False
        prompt_start = perf_counter()
        pretokenized_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"]
        prompt_done = perf_counter()
        if pretokenized_prompt.shape[1] > config.max_position_embeddings:
            parser.error("Prompt exceeds the BitNet context limit")
        try:
            if __package__:
                from .bitnet_planning import profile_jobs as _adaptive_jobs
                from .bitnet_planning import resolve_plans
            else:
                from bitnet_planning import profile_jobs as _adaptive_jobs
                from bitnet_planning import resolve_plans
        except ImportError:
            from scripts.bitnet_planning import profile_jobs as _adaptive_jobs
            from scripts.bitnet_planning import resolve_plans
        profile_result = profile_manager.initialize(
            profile_jobs=lambda hardware: _adaptive_jobs(
                root,
                hardware,
                shape_model,
                int(pretokenized_prompt.shape[1]),
            ),
            budget_seconds=args.hardware_profile_budget,
            force=args.reprofile,
        )
        constraints = {}
        if args.backend is not None:
            constraints["backend"] = args.backend
        if args.native_threads is not None or args.threads is not None:
            constraints["native_threads"] = native_threads
        if args.threads is not None or args.torch_threads is not None:
            constraints["torch_threads"] = torch_threads
        if args.torch_interop_threads is not None:
            constraints["torch_interop_threads"] = torch_interop_threads
        planner_result = resolve_plans(
            profile_manager,
            profile_result,
            shape_model,
            int(pretokenized_prompt.shape[1]),
            generation_tokens=(
                args.planner_generation_tokens
                if args.planner_generation_tokens is not None
                else args.max_new_tokens
            ),
            constraints=constraints,
        )
        if planner_result.get("configuration"):
            adaptive_configuration = planner_result["configuration"]
            try:
                from bananamilkshakes.core.bitnet_backend import resolve_backend

                resolve_backend(adaptive_configuration["backend"])
            except (RuntimeError, ValueError) as error:
                if args.backend is not None:
                    raise
                planner_result = planner_result | {
                    "status": "runtime_rejected",
                    "configuration": None,
                    "rationale": f"runtime validation rejected saved recommendation: {error}",
                }
                adaptive_configuration = None
                native_threads = initial_native_threads
                torch_threads = initial_torch_threads
                torch_interop_threads = initial_torch_interop_threads
        if adaptive_configuration:
            native_threads = adaptive_configuration["native_threads"]
            torch_threads = adaptive_configuration["torch_threads"]
            torch_interop_threads = adaptive_configuration["torch_interop_threads"]
        adaptive_prepared = True
        if _report_mode(args) == "human":
            emit(profile_result, lines=profile_run_lines(profile_result))
            emit(
                planner_result,
                lines=_planner_lines(planner_result),
            )

    try:
        effective_torch_threads, effective_torch_interop_threads = (
            configure_torch_threads(
                torch,
                torch_threads,
                None if adaptive_prepared else torch_interop_threads,
            )
        )
    except RuntimeError as error:
        parser.error(str(error))

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            'Install BitNet tokenizer support with `python -m pip install -e ".[bitnet]"`'
        ) from error

    from bananamilkshakes.core.bitnet import ARCHITECTURE, load_bitnet
    from bananamilkshakes.core.bitnet_backend import backend_runtime_metadata
    from bananamilkshakes.runtime.inference import InferenceSession

    try:
        if __package__:
            from .verify_rocm import select_device
        else:
            from verify_rocm import select_device
    except ImportError:
        from scripts.verify_rocm import select_device

    dependency_ready = perf_counter()
    selected_device = args.device if placement is None else placement["prefill_device"]
    device = select_device(
        "cpu" if placement and placement["hybrid"] else selected_device
    )
    discovery_start = perf_counter()
    if not Path(args.model).exists():
        parser.error(f"Model path does not exist: {args.model}")
    discovery_seconds = perf_counter() - discovery_start
    timings = {}
    load_start = perf_counter()
    if placement and placement["hybrid"]:
        model = load_bitnet(
            args.model, device="cpu", backend="reference", timings=timings
        )
        model.configure_hybrid(
            prefill_device=select_device(placement["prefill_device"]),
            decode_backend=placement["decode_backend"],
            threads=native_threads,
            release_prefill_model_after_prefill=placement[
                "release_prefill_model_after_prefill"
            ],
        )
    else:
        backend = (
            (
                args.backend
                or (
                    adaptive_configuration["backend"]
                    if adaptive_configuration
                    else "reference"
                )
            )
            if placement is None
            else placement["prefill_backend"]
        )
        model = load_bitnet(
            args.model,
            device=device,
            backend=backend,
            timings=timings,
            native_threads=native_threads,
        )
    loaded = perf_counter()
    if getattr(model, "architecture", None) != ARCHITECTURE:
        parser.error("The selected checkpoint is not a supported BitNet model")
    selected_backend = model.execution_backend_name
    if args.share_activation_quantization:
        try:
            model.set_shared_activation_quantization(True)
        except RuntimeError as error:
            parser.error(str(error))
    profile = {
        name: 0.0
        for name in (
            "activation_quantization_seconds",
            "activation_quantization_calls",
            "activation_quantization_reuse_hits",
            "packed_weight_unpack_seconds",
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
            "temporary_uint8_allocation_seconds",
            "packed_byte_decode_and_validation_seconds",
            "temporary_bf16_allocation_and_conversion_seconds",
            "matrix_multiplication_seconds",
            "output_rescaling_seconds",
            "attention_seconds",
            "feed_forward_seconds",
            "kv_cache_concat_seconds",
        )
    }
    if args.profile:
        modules = (
            model.execution_modules()
            if hasattr(model, "execution_modules")
            else model.modules()
        )
        for module in modules:
            if module.__class__.__name__ in {"BitLinear", "_Attention", "_Block"}:
                module.profile_timings = profile
    if pretokenized_prompt is None:
        tokenizer_start = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer_loaded = perf_counter()
        tokenizer.clean_up_tokenization_spaces = False
        prompt_start = perf_counter()
        pretokenized_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"]
        prompt_done = perf_counter()
    prompt = pretokenized_prompt.to(model.embedding.weight.device)
    if prompt.shape[1] > model.config.max_position_embeddings:
        parser.error("Prompt exceeds the BitNet context limit")
    if args.adaptive_execution == "on" and not adaptive_prepared:
        planner_result = {
            "status": "insufficient",
            "rationale": "hardware profiling is disabled"
            if args.hardware_profile == "off"
            else "adaptive CPU planning requires the ordinary CPU placement",
        }
        if _report_mode(args) == "human":
            emit(
                planner_result,
                lines=["[Planner] Insufficient measurements. Using existing backend."],
            )
    execution_placement = placement or {
        "hybrid": False,
        "prefill_device": args.device,
        "decode_device": args.device,
        "prefill_backend": model.execution_backend_name,
        "decode_backend": model.execution_backend_name,
    }
    if args.startup_only:
        runtime_metadata = backend_runtime_metadata(
            selected_backend, _execution_backend(model)
        )
        stats = {
            "python_and_dependency_import_seconds": dependency_ready - _process_start,
            "checkpoint_discovery_seconds": discovery_seconds,
            "checkpoint_integrity_verification_seconds": timings.get(
                "integrity_verification_seconds"
            ),
            "safetensors_loading_seconds": timings.get("safetensors_loading_seconds"),
            "model_construction_seconds": timings.get("model_construction_seconds"),
            "checkpoint_assignment_seconds": timings.get(
                "checkpoint_assignment_seconds"
            ),
            "model_loading_seconds": loaded - load_start,
            "backend_setup_seconds": timings.get("backend_setup_seconds"),
            "requested_backend": args.backend or "reference",
            "shared_activation_quantization": args.share_activation_quantization,
            "selected_backend": selected_backend,
            "native_worker_count": model.effective_native_worker_count,
            "native_worker_pool_size_configured": runtime_metadata[
                "native_worker_count_configured"
            ],
            "native_execution_metadata": runtime_metadata,
            "effective_cpu_affinity": effective_cpus,
            "native_worker_affinities": native_worker_affinities(
                _native_worker_ids(model)
            ),
            "pytorch_thread_count": torch.get_num_threads(),
            "pytorch_interop_thread_count": torch.get_num_interop_threads(),
            "native_threads_requested": initial_native_threads
            if adaptive_configuration
            else native_threads,
            "native_threads_effective": model.effective_native_worker_count,
            "torch_threads_requested": initial_torch_threads
            if adaptive_configuration
            else torch_threads,
            "torch_threads_effective": effective_torch_threads,
            "torch_interop_threads_requested": initial_torch_interop_threads
            if adaptive_configuration
            else torch_interop_threads,
            "torch_interop_threads_effective": effective_torch_interop_threads,
            "execution_placement": execution_placement,
            "hybrid_memory_and_transfer": model.hybrid_statistics(),
            "hardware_profile": profile_result,
            "tokenizer_initialization_seconds": tokenizer_loaded - tokenizer_start,
            "prompt_tokenization_seconds": prompt_done - prompt_start,
            "prompt_tokens": int(prompt.shape[1]),
            "peak_process_ram_bytes": _peak_ram_bytes(),
        }
        if args.stats_json:
            _write_stats(stats, args.stats_json)
        if args.benchmark_result_json:
            _write_stats({"results": [stats]}, args.benchmark_result_json)
        emit(
            stats,
            mode=_report_mode(args),
            lines=["[Inference] Startup and tokenization complete."],
        )
        return
    session = InferenceSession(model)
    generated_ids = []
    emitted = ""
    generation_start = perf_counter()
    prefill_done = None
    first_token = None
    stream = None
    cancelled = False
    try:
        stream = session.generate_stream(prompt, args.max_new_tokens)
        for token in _until_eos(stream, tokenizer.all_special_ids):
            now = perf_counter()
            if prefill_done is None:
                prefill_done = now
            if first_token is None:
                first_token = now
            token_id = int(token[0, 0])
            generated_ids.append(token_id)
            visible, emitted_next = _decode_update(tokenizer, generated_ids, emitted)
            if visible:
                if "first_visible_output_seconds" not in timings:
                    timings["first_visible_output_seconds"] = (
                        perf_counter() - _process_start
                    )
                if not args.json:
                    sys.stdout.write(visible)
                    sys.stdout.flush()
                emitted = emitted_next
        stream.close()
    except KeyboardInterrupt:
        cancelled = True
        if not args.json:
            print("\nGeneration cancelled.", file=sys.stderr)
    finally:
        if stream is not None:
            stream.close()
        session.close()
    finished = perf_counter()
    final_text = _final_decode(tokenizer, generated_ids)
    # The incremental decoder holds an incomplete UTF-8 replacement until more tokens arrive.
    if (
        not args.json
        and len(final_text) > len(emitted)
        and final_text.startswith(emitted)
    ):
        sys.stdout.write(final_text[len(emitted) :])
        sys.stdout.flush()
    if not args.json:
        print(file=sys.stdout, flush=True)
    total = max(finished - generation_start, 1e-12)
    prefill_seconds = max((prefill_done or finished) - generation_start, 1e-12)
    decode_seconds = max(finished - (first_token or finished), 1e-12)
    runtime_metadata = backend_runtime_metadata(
        selected_backend, _execution_backend(model)
    )
    packed = sum(
        t.numel() * t.element_size()
        for name, t in model.named_buffers()
        if name.endswith(".weight") and t.dtype == torch.uint8
    )
    largest_projection = max(
        (
            module.out_features * module.in_features * 2
            for module in model.modules()
            if module.__class__.__name__ == "BitLinear"
        ),
        default=0,
    )
    native_workspace = max(
        (
            prompt.shape[1]
            * (module.in_features * 4 + module.out_features * (8 + 4 + 4 + 2))
            for module in model.modules()
            if module.__class__.__name__ == "BitLinear"
        ),
        default=0,
    )
    native_backend = model.execution_backend_name.startswith("packed-")
    stats = {
        "python_and_dependency_import_seconds": dependency_ready - _process_start,
        "checkpoint_discovery_seconds": discovery_seconds,
        "checkpoint_integrity_verification_seconds": timings.get(
            "integrity_verification_seconds"
        ),
        "safetensors_loading_seconds": timings.get("safetensors_loading_seconds"),
        "model_construction_seconds": timings.get("model_construction_seconds"),
        "checkpoint_assignment_seconds": timings.get("checkpoint_assignment_seconds"),
        "model_loading_seconds": loaded - load_start,
        "backend_setup_seconds": timings.get("backend_setup_seconds"),
        "tokenizer_initialization_seconds": tokenizer_loaded - tokenizer_start,
        "prompt_tokenization_seconds": prompt_done - prompt_start,
        "prompt_tokens": int(prompt.shape[1]),
        "generated_tokens": len(generated_ids),
        "cancelled": cancelled,
        "prefill_seconds": prefill_seconds,
        "prefill_tokens_per_second": int(prompt.shape[1]) / prefill_seconds,
        "time_to_first_token_including_startup_seconds": None
        if first_token is None
        else first_token - _process_start,
        "time_to_first_token_excluding_startup_seconds": None
        if first_token is None
        else first_token - generation_start,
        "first_visible_output_seconds": timings.get("first_visible_output_seconds"),
        "decode_tokens_per_second": max(len(generated_ids) - 1, 0) / decode_seconds,
        "total_generation_seconds": total,
        "peak_process_ram_bytes": _peak_ram_bytes(),
        "packed_weight_storage_bytes": packed,
        "temporary_unpacked_weight_peak_bytes_estimate": (
            0 if native_backend else largest_projection + largest_projection // 2
        ),
        "temporary_native_workspace_peak_bytes_estimate": (
            native_workspace if native_backend else 0
        ),
        "device": str(device),
        "requested_backend": args.backend or "reference",
        "selected_backend": selected_backend,
        "native_worker_count": model.effective_native_worker_count,
        "native_worker_pool_size_configured": runtime_metadata[
            "native_worker_count_configured"
        ],
        "native_execution_metadata": runtime_metadata,
        "requested_cpu_affinity": args.cpu_affinity,
        "effective_cpu_affinity": effective_cpus,
        "native_worker_thread_ids": _native_worker_ids(model),
        "native_worker_affinities": native_worker_affinities(_native_worker_ids(model)),
        "pytorch_thread_count": torch.get_num_threads(),
        "pytorch_interop_thread_count": torch.get_num_interop_threads(),
        "native_threads_requested": initial_native_threads
        if adaptive_configuration
        else native_threads,
        "native_threads_effective": model.effective_native_worker_count,
        "torch_threads_requested": initial_torch_threads
        if adaptive_configuration
        else torch_threads,
        "torch_threads_effective": effective_torch_threads,
        "torch_interop_threads_requested": initial_torch_interop_threads
        if adaptive_configuration
        else torch_interop_threads,
        "torch_interop_threads_effective": effective_torch_interop_threads,
        "execution_placement": execution_placement,
        "hybrid_memory_and_transfer": model.hybrid_statistics(),
        "hardware_profile": profile_result,
        "adaptive_execution": planner_result,
    }
    if args.profile:
        stats["profile"] = profile
    if args.stats_json:
        _write_stats(stats, args.stats_json)
    if args.benchmark_result_json:
        _write_stats({"results": [stats]}, args.benchmark_result_json)
    if args.json:
        emit(
            {
                "generated_text": final_text,
                "generated_token_ids": generated_ids,
                "statistics": stats,
            },
            mode="json",
        )
    else:
        from bananamilkshakes.runtime.cli_reporting import inference_summary

        emit(stats, mode=_report_mode(args), lines=inference_summary(stats))


def _native_worker_ids(model):
    backend = next(
        (
            module.execution_backend
            for module in model.modules()
            if hasattr(module, "execution_backend")
            and module.execution_backend is not None
        ),
        None,
    )
    return (
        backend.worker_thread_ids()
        if backend is not None and hasattr(backend, "worker_thread_ids")
        else []
    )


if __name__ == "__main__":
    main()
