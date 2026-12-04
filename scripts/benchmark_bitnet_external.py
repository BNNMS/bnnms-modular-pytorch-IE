"""Bounded, resumable comparison with Microsoft's official bitnet.cpp CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from cpu_affinity import apply_cpu_affinity, cpu_topology
from resumable_cases import _atomic_write, run_resumable_cases

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / ".cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127"
DEFAULT_UPSTREAM = ROOT / ".cache/external-bitnet/BitNet"
DEFAULT_OUTPUT = ROOT / "benchmark-results/ie-022-external.json"
UPSTREAM_COMMIT = "0b341e582afbf9e1011f24744b554c96a3477eb5"
PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
)
DECODE_EVAL_RE = re.compile(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs")
LOAD_RE = re.compile(r"load time\s*=\s*([\d.]+)\s*ms")
TOTAL_RE = re.compile(r"total time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")
SYSTEM_INFO_RE = re.compile(r"system_info:\s*(.*)")
TOKEN_IDS_RE = re.compile(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]")
_ACTIVE_CHILD: subprocess.Popen | None = None


class CaseTimeout(RuntimeError):
    """Identify a worker-level per-case timeout to the resumable case runner."""


def _kill_active_child(_signum, _frame):
    child = _ACTIVE_CHILD
    if child is not None and child.poll() is None:
        if os.name == "posix":
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            child.terminate()


def parse_token_ids(stdout: str) -> list[int]:
    """Parse `llama-tokenize --ids` output without accepting unrelated text."""
    match = TOKEN_IDS_RE.search(stdout)
    if not match:
        raise ValueError("tokenizer output did not contain a token-ID list")
    values = json.loads(match.group(0))
    if not isinstance(values, list) or any(type(value) is not int for value in values):
        raise ValueError("tokenizer output was not an integer token-ID list")
    return values


def verify_prompt_tokens(
    tokenize_executable, model, rendered_prompt, expected_ids, timeout
):
    command = [
        str(tokenize_executable),
        "--model",
        str(model),
        "--prompt",
        rendered_prompt,
        "--ids",
        "--log-disable",
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, check=False
    )
    if result.returncode:
        raise RuntimeError(
            f"llama-tokenize failed ({result.returncode}): {result.stderr[-1500:]}"
        )
    actual_ids = parse_token_ids(result.stdout)
    if actual_ids != expected_ids:
        first = next(
            (
                index
                for index, (left, right) in enumerate(
                    zip(actual_ids, expected_ids, strict=False)
                )
                if left != right
            ),
            min(len(actual_ids), len(expected_ids)),
        )
        raise ValueError(
            "HF and GGUF token IDs differ "
            f"(hf={len(expected_ids)}, gguf={len(actual_ids)}, first_difference={first})"
        )
    return actual_ids


def build_llama_command(
    executable,
    model,
    prompt,
    *,
    generated_tokens,
    threads,
    context_size=4096,
    temperature=0.0,
    seed=1,
):
    """Construct explicit CPU greedy invocation, with no implicit chat wrapper."""
    if threads < 1 or generated_tokens < 1 or context_size < 1:
        raise ValueError("threads, generated_tokens and context_size must be positive")
    return [
        str(executable),
        "--model",
        str(model),
        "--prompt",
        prompt,
        "--predict",
        str(generated_tokens),
        "--threads",
        str(threads),
        "--threads-batch",
        str(threads),
        "--ctx-size",
        str(context_size),
        "--temp",
        str(temperature),
        "--seed",
        str(seed),
        "--cache-type-k",
        "bf16",
        "--cache-type-v",
        "bf16",
        "--no-conversation",
        "--no-display-prompt",
        "--simple-io",
        "--no-warmup",
    ]


def parse_llama_metrics(stdout: str, stderr: str, wall_seconds: float) -> dict:
    """Parse pinned llama.cpp timing records; missing values stay null."""
    output = stdout or ""
    diagnostics = stderr or ""
    prompt = PROMPT_EVAL_RE.search(diagnostics)
    decode = DECODE_EVAL_RE.search(diagnostics)
    load = LOAD_RE.search(diagnostics)
    total = TOTAL_RE.search(diagnostics)
    system_info = SYSTEM_INFO_RE.search(diagnostics)
    prompt_ms = float(prompt.group(1)) if prompt else None
    prompt_tokens = int(prompt.group(2)) if prompt else None
    decode_ms = float(decode.group(1)) if decode else None
    decode_runs = int(decode.group(2)) if decode else None
    load_ms = float(load.group(1)) if load else None
    total_ms = float(total.group(1)) if total else None
    generated_tokens = decode_runs + 1 if decode_runs is not None else None
    return {
        "status": "completed" if prompt and decode else "metrics_missing",
        "actual_prompt_tokens": prompt_tokens,
        "requested_generation_tokens": None,
        "actual_generated_tokens": generated_tokens,
        "prompt_eval_seconds": None if prompt_ms is None else prompt_ms / 1000,
        "prefill_tokens_per_second": (
            None
            if prompt_ms is None or not prompt_ms or not prompt_tokens
            else prompt_tokens * 1000 / prompt_ms
        ),
        "decode_forward_passes": decode_runs,
        "decode_seconds": None if decode_ms is None else decode_ms / 1000,
        "decode_tokens_per_second": (
            None
            if decode_ms is None or not decode_ms or decode_runs is None
            else decode_runs * 1000 / decode_ms
        ),
        "model_loading_seconds": None if load_ms is None else load_ms / 1000,
        "llama_total_timing_seconds": None if total_ms is None else total_ms / 1000,
        "upstream_runtime_system_info": system_info.group(1).strip()
        if system_info
        else None,
        "subprocess_wall_seconds": wall_seconds,
        "time_to_first_output_including_startup_seconds": None,
        "time_to_first_output_excluding_model_load_seconds": None,
        "peak_process_ram_bytes": None,
        "generated_text": output.strip() or None,
        "diagnostics_tail": diagnostics[-2000:] if not prompt or not decode else None,
    }


def _run_capture(command, timeout, *, env=None):
    """Capture a child process and time the first visible stdout bytes."""
    global _ACTIVE_CHILD
    started = time.perf_counter()
    _ACTIVE_CHILD = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
        start_new_session=(os.name == "posix"),
    )
    first_output = [None]
    chunks = {"stdout": [], "stderr": []}

    def read_stream(name, stream):
        # Read character-by-character so buffered read(size) cannot delay the
        # first-output timestamp until the child has produced a full block.
        for chunk in iter(lambda: stream.read(1), ""):
            if name == "stdout" and chunk and first_output[0] is None:
                first_output[0] = time.perf_counter() - started
            chunks[name].append(chunk)

    threads = [
        threading.Thread(target=read_stream, args=("stdout", _ACTIVE_CHILD.stdout)),
        threading.Thread(target=read_stream, args=("stderr", _ACTIVE_CHILD.stderr)),
    ]
    for thread in threads:
        thread.start()
    try:
        return_code = _ACTIVE_CHILD.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_active_child(signal.SIGTERM, None)
        try:
            _ACTIVE_CHILD.wait(timeout=2)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(_ACTIVE_CHILD.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                _ACTIVE_CHILD.kill()
            _ACTIVE_CHILD.wait()
        for thread in threads:
            thread.join(timeout=2)
        elapsed = time.perf_counter() - started
        _ACTIVE_CHILD = None
        raise subprocess.TimeoutExpired(
            command, timeout, output="".join(chunks["stdout"])
        )
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    child = _ACTIVE_CHILD
    _ACTIVE_CHILD = None
    try:
        peak_rss = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024)
    except (AttributeError, OSError):
        peak_rss = None
    return {
        "returncode": return_code,
        "stdout": "".join(chunks["stdout"]),
        "stderr": "".join(chunks["stderr"]),
        "wall_seconds": elapsed,
        "first_output_seconds": first_output[0],
        "peak_process_ram_bytes": peak_rss,
        "pid": child.pid,
    }


def _engine_command(args, case, prompt_content):
    command = [
        sys.executable,
        str(ROOT / "scripts/run_bitnet.py"),
        "--model",
        str(args.model),
        "--prompt",
        prompt_content,
        "--max-new-tokens",
        str(case["generation_tokens"]),
        "--device",
        "cpu",
        "--json",
    ]
    if case["backend"] == "adaptive":
        command.extend(
            [
                "--adaptive-execution",
                "on",
                "--hardware-profile",
                "auto",
                "--hardware-profile-budget",
                "0",
                "--planner-generation-tokens",
                str(case["generation_tokens"]),
                "--planner-prefill-rows",
                str(case["requested_prompt_tokens"]),
                "--hardware-profile-dir",
                str(args.adaptive_profile_dir),
            ]
        )
    else:
        command.extend(
            [
                "--hardware-profile",
                "off",
                "--backend",
                case["backend"],
                "--native-threads",
                str(case["native_threads"]),
                "--torch-threads",
                "1",
                "--torch-interop-threads",
                "1",
            ]
        )
    if args.cpu_affinity:
        command.extend(("--cpu-affinity", args.cpu_affinity))
    return command


def _run_engine_worker(args, case):
    try:
        result = _run_capture(
            _engine_command(args, case, args.prompt_content), args.case_timeout
        )
    except subprocess.TimeoutExpired as error:
        raise CaseTimeout(f"run_bitnet.py exceeded {args.case_timeout:g}s") from error
    if result["returncode"]:
        raise RuntimeError(
            f"engine subprocess exited {result['returncode']}: "
            f"{result['stderr'][-1500:]}"
        )
    payload = json.loads(result["stdout"])
    stats = payload["statistics"]
    plan = stats.get("adaptive_execution") or {"status": "not_requested"}
    generated_ids = payload.get("generated_token_ids")
    effective_backend = stats.get("selected_backend")
    adaptive_status = plan.get("status")
    optimized = case["backend"] != "adaptive" or (
        adaptive_status == "optimized"
        and effective_backend == "packed-avx2-threaded"
        and stats.get("native_worker_count")
    )
    row = {
        **case,
        "status": "completed" if optimized else "adaptive_fallback",
        "actual_prompt_tokens": stats.get("prompt_tokens"),
        "actual_generated_tokens": stats.get("generated_tokens"),
        "generated_token_ids": generated_ids,
        "generated_text": payload.get("generated_text"),
        "selected_backend": effective_backend,
        "adaptive_plan_status": adaptive_status,
        "adaptive_decision_reason": plan.get("decision_reason"),
        "adaptive_measurement_coverage": plan.get("coverage"),
        "native_threads_requested": stats.get("native_threads_requested"),
        "native_workers_observed": stats.get("native_worker_count"),
        "native_pool_size_configured": stats.get("native_worker_pool_size_configured"),
        "pytorch_threads_effective": stats.get("pytorch_thread_count"),
        "pytorch_interop_threads_effective": stats.get("pytorch_interop_thread_count"),
        "effective_cpu_affinity": stats.get("effective_cpu_affinity"),
        "model_loading_seconds": stats.get("model_loading_seconds"),
        "backend_setup_seconds": stats.get("backend_setup_seconds"),
        "prefill_seconds": stats.get("prefill_seconds"),
        "prefill_tokens_per_second": stats.get("prefill_tokens_per_second"),
        "time_to_first_token_including_startup_seconds": stats.get(
            "time_to_first_token_including_startup_seconds"
        ),
        "time_to_first_token_excluding_startup_seconds": stats.get(
            "time_to_first_token_excluding_startup_seconds"
        ),
        "decode_tokens_per_second": stats.get("decode_tokens_per_second"),
        "total_generation_seconds": stats.get("total_generation_seconds"),
        "peak_process_ram_bytes": stats.get("peak_process_ram_bytes"),
        "packed_weight_storage_bytes": stats.get("packed_weight_storage_bytes"),
        "timing_method": "run_bitnet.py monotonic timing; model loaded once per invocation",
        "subprocess_wall_seconds": result["wall_seconds"],
        "sampled_output_first_byte_seconds": result["first_output_seconds"],
    }
    return row


def _run_external_worker(args, case):
    command = build_llama_command(
        args.llama_cli,
        args.upstream_model,
        args.prompt_rendered,
        generated_tokens=case["generation_tokens"],
        threads=case["threads"],
        context_size=args.context_size,
    )
    try:
        result = _run_capture(command, args.case_timeout)
    except subprocess.TimeoutExpired as error:
        raise CaseTimeout(
            f"official llama-completion exceeded {args.case_timeout:g}s"
        ) from error
    if result["returncode"]:
        raise RuntimeError(
            f"official llama-completion exited {result['returncode']}: "
            f"{result['stderr'][-1500:]}"
        )
    metrics = parse_llama_metrics(
        result["stdout"], result["stderr"], result["wall_seconds"]
    )
    if metrics["status"] != "completed":
        raise RuntimeError(
            "official llama-completion did not emit both prompt and decode timing records: "
            f"{metrics['diagnostics_tail']}"
        )
    metrics["requested_generation_tokens"] = case["generation_tokens"]
    metrics["time_to_first_output_including_startup_seconds"] = result[
        "first_output_seconds"
    ]
    if (
        result["first_output_seconds"] is not None
        and metrics["model_loading_seconds"] is not None
    ):
        metrics["time_to_first_output_excluding_model_load_seconds"] = max(
            0.0, result["first_output_seconds"] - metrics["model_loading_seconds"]
        )
    metrics["peak_process_ram_bytes"] = result["peak_process_ram_bytes"]
    metrics["generated_text"] = result["stdout"].strip() or None
    return {
        **case,
        **metrics,
        "backend_identity": "official bitnet.cpp x86 I2_S CPU path, runtime dispatch",
        "requested_threads": case["threads"],
        "observed_worker_count": None,
        "effective_cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "model_artifact_bytes": Path(args.upstream_model).stat().st_size,
        "timing_method": "pinned llama.cpp context perf timings; load reported separately",
        "requested_kv_cache": "bf16 K and V",
    }


def _worker_main(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--worker-kind", choices=("engine", "external"), required=True)
    parser.add_argument("--worker-report", type=Path, required=True)
    parser.add_argument("--case-json", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--upstream-model", type=Path)
    parser.add_argument(
        "--upstream-executable", "--llama-cli", dest="llama_cli", type=Path
    )
    parser.add_argument("--adaptive-profile-dir", type=Path)
    parser.add_argument("--prompt-content", required=True)
    parser.add_argument("--prompt-rendered", required=True)
    parser.add_argument("--case-timeout", type=float, required=True)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--cpu-affinity")
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _kill_active_child)
    case = json.loads(args.case_json)
    try:
        row = (
            _run_engine_worker(args, case)
            if args.worker_kind == "engine"
            else _run_external_worker(args, case)
        )
    except CaseTimeout as error:
        print(f"external qualification case timed out: {error}", file=sys.stderr)
        return 124
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"external qualification worker failed: {error}", file=sys.stderr)
        return 1
    _atomic_write(args.worker_report, {"results": [row]})
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Unable to read Git revision for {path}: {result.stderr}")
    return result.stdout.strip()


def _host_hardware_metadata(effective_cpus):
    cpu_model = None
    flags = set()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition(":")
            if not separator:
                continue
            if key.strip().lower() in {"model name", "hardware"} and not cpu_model:
                cpu_model = value.strip()
            elif key.strip().lower() in {"flags", "features"} and not flags:
                flags = set(value.split())
    selected_features = (
        "avx2",
        "avx512f",
        "avx512_vnni",
        "avx512_bf16",
        "fma",
        "f16c",
        "bmi2",
    )
    hardware = {
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "effective_affinity": sorted(effective_cpus),
        "topology": cpu_topology(),
        "runtime_isa_flags": sorted(
            feature for feature in selected_features if feature in flags
        ),
    }
    hardware["fingerprint_sha256"] = hashlib.sha256(
        json.dumps(hardware, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return hardware


def _cmake_build_metadata(upstream_root):
    cache = upstream_root / "build/CMakeCache.txt"
    if not cache.is_file():
        return None
    values = {}
    wanted = {
        "CMAKE_BUILD_TYPE",
        "CMAKE_C_COMPILER",
        "CMAKE_CXX_COMPILER",
        "CMAKE_CXX_COMPILER_VERSION",
        "BITNET_X86_TL2",
        "LLAMA_BUILD_COMMON",
        "LLAMA_BUILD_TOOLS",
        "GGML_NATIVE",
    }
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("//", "#")) or ":" not in line:
            continue
        key, _, remainder = line.partition(":")
        _, _, value = remainder.partition("=")
        if key in wanted:
            values[key] = value
    return values


def _checkpoint_metadata_hashes(model):
    names = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    )
    return {name: _sha256(model / name) for name in names if (model / name).is_file()}


def _prompt_for_rows(tokenizer, target):
    """Create deterministic plain text whose real chat-template token count is target."""
    for repeats in range(max(0, target - 16), target + 1):
        content = "Hello" + " banana" * repeats
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = tokenizer(rendered, add_special_tokens=True)["input_ids"]
        if len(ids) == target:
            return content, rendered, list(ids)
    raise ValueError(f"could not construct an exact {target}-token chat prompt")


def _engine_prompt_ids(tokenizer, content):
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )["input_ids"][0].tolist()
    return [int(token) for token in tokens]


def _case_detail(
    engine,
    prompt_tokens,
    prompt_ids,
    engine_prompt_ids,
    generation_tokens,
    threads,
    sample,
    warmup,
):
    backend = (
        "adaptive"
        if engine == "adaptive"
        else "bitnet.cpp-i2_s"
        if engine == "bitnet.cpp-i2_s"
        else "packed-avx2-threaded"
    )
    return {
        "engine": engine,
        "backend": backend,
        "requested_prompt_tokens": prompt_tokens,
        "actual_prompt_tokens": len(prompt_ids),
        "prompt_token_ids_sha256": hashlib.sha256(
            json.dumps(prompt_ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "upstream_prompt_token_ids_sha256": hashlib.sha256(
            json.dumps(prompt_ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "engine_prompt_token_ids_sha256": hashlib.sha256(
            json.dumps(engine_prompt_ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "engine_prompt_token_count": len(engine_prompt_ids),
        "prompt_token_sequences_equal": engine_prompt_ids == prompt_ids,
        "prompt_token_sequence_difference": (
            "none"
            if engine_prompt_ids == prompt_ids
            else "upstream_only_leading_bos"
            if len(prompt_ids) == len(engine_prompt_ids) + 1
            and prompt_ids[0] == 128000
            and prompt_ids[1:] == engine_prompt_ids
            else "other_token_sequence_difference"
        ),
        "generation_tokens": generation_tokens,
        "threads": threads,
        "native_threads": threads if engine == "packed-avx2-threaded" else None,
        "torch_threads": 1 if engine == "packed-avx2-threaded" else None,
        "sample": sample,
        "warmup": warmup,
    }


def _build_cases(args, prompt_data):
    cases = []
    # Pair systems by prompt and sample index to reduce time-order bias. One
    # discarded process warmup precedes measured samples for each configuration.
    for prompt_tokens, (content, rendered, ids, engine_ids) in prompt_data.items():
        conditions = [
            ("packed-avx2-threaded", 4),
            ("packed-avx2-threaded", 8),
            ("adaptive", None),
            ("bitnet.cpp-i2_s", 4),
            ("bitnet.cpp-i2_s", 8),
        ]
        for engine, threads in conditions:
            detail = _case_detail(
                engine,
                prompt_tokens,
                ids,
                engine_ids,
                args.generation_tokens,
                threads,
                0,
                True,
            )
            cases.append(_make_case(args, detail, content, rendered, engine))
        for sample in range(1, args.samples + 1):
            for engine, threads in conditions:
                detail = _case_detail(
                    engine,
                    prompt_tokens,
                    ids,
                    engine_ids,
                    args.generation_tokens,
                    threads,
                    sample,
                    False,
                )
                cases.append(_make_case(args, detail, content, rendered, engine))
    return cases


def _make_case(args, detail, content, rendered, engine):
    case_id = json.dumps(detail, sort_keys=True)

    def command(output):
        kind = "external" if engine == "bitnet.cpp-i2_s" else "engine"
        values = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-kind",
            kind,
            "--worker-report",
            str(output),
            "--case-json",
            json.dumps(detail, sort_keys=True),
            "--model",
            str(args.model),
            "--prompt-content",
            content,
            "--prompt-rendered",
            rendered,
            "--case-timeout",
            str(args.case_timeout),
            "--context-size",
            str(args.context_size),
        ]
        if args.upstream_model:
            values.extend(("--upstream-model", str(args.upstream_model)))
        if args.llama_cli:
            values.extend(("--llama-cli", str(args.llama_cli)))
        if args.adaptive_profile_dir:
            values.extend(("--adaptive-profile-dir", str(args.adaptive_profile_dir)))
        if args.cpu_affinity:
            values.extend(("--cpu-affinity", args.cpu_affinity))
        return values

    return {"id": case_id, "detail": detail, "command": command}


def _summary(report):
    rows = report.get("results", [])
    measured = [row for row in rows if not row.get("warmup")]
    groups = {}
    for row in measured:
        engine = row.get("engine", "unknown")
        prompt = row.get(
            "requested_prompt_tokens", row.get("actual_prompt_tokens", "unknown")
        )
        if engine == "adaptive":
            threads = row.get("native_workers_observed") or "joint"
        else:
            threads = row.get("threads") or row.get("native_threads") or "unknown"
        groups.setdefault((engine, prompt, threads), []).append(row)
    summary = {}
    for (engine, prompt, threads), subset in sorted(
        groups.items(), key=lambda item: tuple(map(str, item[0]))
    ):
        valid = [row for row in subset if row.get("status") == "completed"]
        durations = [
            row.get("total_generation_seconds") or row.get("llama_total_timing_seconds")
            for row in valid
        ]
        durations = [value for value in durations if isinstance(value, (int, float))]

        def median(field, records=valid):
            values = [
                row.get(field)
                for row in records
                if isinstance(row.get(field), (int, float))
            ]
            return statistics.median(values) if values else None

        engine_prompt_counts = sorted(
            {
                row["engine_prompt_token_count"]
                for row in subset
                if row.get("engine_prompt_token_count") is not None
            }
        )
        actual_prompt_counts = sorted(
            {
                row["actual_prompt_tokens"]
                for row in subset
                if row.get("actual_prompt_tokens") is not None
            }
        )
        summary[f"{engine}:{prompt}:native{threads}"] = {
            "requested_prompt_tokens": prompt if isinstance(prompt, int) else None,
            "actual_prompt_token_counts": actual_prompt_counts,
            "engine_prompt_token_counts": engine_prompt_counts,
            "actual_generated_token_counts": sorted(
                {
                    row["actual_generated_tokens"]
                    for row in valid
                    if row.get("actual_generated_tokens") is not None
                }
            ),
            "median_prefill_tokens_per_second": median("prefill_tokens_per_second"),
            "median_decode_tokens_per_second": median("decode_tokens_per_second"),
            "median_model_loading_seconds": median("model_loading_seconds"),
            "median_time_to_first_token_including_startup_seconds": median(
                "time_to_first_token_including_startup_seconds"
            ),
            "attempted_samples": len(subset),
            "completed_samples": len(valid),
            "fallback_samples": sum(
                row.get("status") == "adaptive_fallback" for row in subset
            ),
            "median_inference_seconds": statistics.median(durations)
            if durations
            else None,
            "mad_seconds": statistics.median(
                abs(value - statistics.median(durations)) for value in durations
            )
            if durations
            else None,
            "adaptive_optimized": bool(valid) and len(valid) == len(subset)
            if engine == "adaptive"
            else None,
            "native_threads": threads if isinstance(threads, int) else None,
            "torch_threads": next(
                (
                    row.get("pytorch_threads_effective")
                    for row in valid
                    if row.get("pytorch_threads_effective") is not None
                ),
                1 if engine == "packed-avx2-threaded" else None,
            ),
        }
    return summary


def _annotate_text_comparisons(report):
    rows = report.get("results", [])
    references = {}
    for row in rows:
        if (
            row.get("engine") == "packed-avx2-threaded"
            and row.get("threads") == 4
            and row.get("status") == "completed"
            and not row.get("warmup")
        ):
            key = (row.get("prompt_token_ids_sha256"), row.get("sample"))
            references[key] = {
                "text": row.get("generated_text"),
                "token_ids": row.get("generated_token_ids"),
            }
    for row in rows:
        if row.get("warmup"):
            continue
        key = (row.get("prompt_token_ids_sha256"), row.get("sample"))
        if key in references and row.get("status") == "completed":
            text = row.get("generated_text")
            reference = references[key]
            row["greedy_text_matches_packed_avx2_4thread"] = (
                text == reference["text"] if text is not None else None
            )
            token_ids = row.get("generated_token_ids")
            row["generated_token_ids_match_packed_avx2_4thread"] = (
                token_ids == reference["token_ids"]
                if token_ids is not None and reference["token_ids"] is not None
                else None
            )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--upstream-model", type=Path)
    parser.add_argument("--llama-cli", type=Path)
    parser.add_argument("--llama-tokenize", type=Path)
    parser.add_argument("--adaptive-profile-dir", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--case-timeout", type=float, default=120.0)
    parser.add_argument("--total-budget-seconds", type=float, default=1200.0)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--cpu-affinity")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rebuild-summary",
        action="store_true",
        help="Recompute summary statistics in an existing report without rerunning cases",
    )
    report_mode = parser.add_mutually_exclusive_group()
    report_mode.add_argument("--debug", action="store_true")
    report_mode.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.rebuild_summary:
        if not args.output.is_file():
            parser.error(f"Existing report not found: {args.output}")
        try:
            report = json.loads(args.output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            parser.error(f"Unable to read existing report: {error}")
        _annotate_text_comparisons(report)
        report["comparison_summary"] = _summary(report)
        _atomic_write(args.output, report)
        if args.json:
            print(json.dumps(report["comparison_summary"], sort_keys=True))
        else:
            print(f"[External benchmark] Summary refreshed in {args.output}.")
        return 0
    if any(value < 1 for value in args.prompt_lengths):
        parser.error("Prompt lengths must be positive")
    if (
        args.generation_tokens < 1
        or args.samples < 1
        or args.case_timeout <= 0
        or args.total_budget_seconds <= 0
    ):
        parser.error("Generation, samples and benchmark budgets must be positive")
    if not args.model.is_dir() or not (args.model / "config.json").is_file():
        parser.error(f"Local model directory is missing config.json: {args.model}")
    if args.adaptive_profile_dir is None:
        parser.error(
            "--adaptive-profile-dir is required for explicit adaptive comparison"
        )
    cli = args.llama_cli or args.upstream_root / "build/bin/llama-completion"
    tokenizer_exe = (
        args.llama_tokenize or args.upstream_root / "build/bin/llama-tokenize"
    )
    model_file = args.upstream_model
    if model_file is None:
        model_file = (
            args.upstream_root / "models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"
        )
    if not cli.is_file() or not os.access(cli, os.X_OK):
        parser.error(
            f"Official llama-completion executable not found or not executable: {cli}"
        )
    if not tokenizer_exe.is_file() or not os.access(tokenizer_exe, os.X_OK):
        parser.error(
            f"Official llama-tokenize executable not found or not executable: {tokenizer_exe}"
        )
    if not model_file.is_file():
        parser.error(f"Converted upstream model file not found: {model_file}")
    args.llama_cli = cli.resolve()
    args.llama_tokenize = tokenizer_exe.resolve()
    args.upstream_model = model_file.resolve()
    args.model = args.model.resolve()
    try:
        effective_cpus = apply_cpu_affinity(args.cpu_affinity)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.clean_up_tokenization_spaces = False
        prompt_data = {}
        for prompt_length in sorted(set(args.prompt_lengths)):
            content, rendered, ids = _prompt_for_rows(tokenizer, prompt_length)
            verify_prompt_tokens(
                args.llama_tokenize,
                args.upstream_model,
                rendered,
                ids,
                min(args.case_timeout, 60),
            )
            prompt_data[prompt_length] = (
                content,
                rendered,
                ids,
                _engine_prompt_ids(tokenizer, content),
            )
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.TimeoutExpired,
    ) as error:
        parser.error(f"Unable to verify identical prompt token IDs: {error}")
    try:
        upstream_revision = _git_revision(args.upstream_root)
        submodule_revision = _git_revision(args.upstream_root / "3rdparty/llama.cpp")
        if upstream_revision != UPSTREAM_COMMIT:
            parser.error(
                f"Expected pinned upstream revision {UPSTREAM_COMMIT}, got {upstream_revision}"
            )
        if submodule_revision != "390c307752ab78fd8189f359d6954c9ba1be74af":
            parser.error(
                f"Unexpected llama.cpp submodule revision: {submodule_revision}"
            )
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    cases = _build_cases(args, prompt_data)
    host_hardware = _host_hardware_metadata(effective_cpus)
    checkpoint_metadata = _checkpoint_metadata_hashes(args.model)
    upstream_build = _cmake_build_metadata(args.upstream_root)
    configuration = {
        "model": str(args.model),
        "upstream_commit": upstream_revision,
        "upstream_submodule_commit": submodule_revision,
        "upstream_build_configuration": upstream_build,
        "host_hardware": host_hardware,
        "checkpoint_metadata_sha256": checkpoint_metadata,
        "upstream_model_path": str(args.upstream_model),
        "upstream_model_sha256": _sha256(args.upstream_model),
        "upstream_model_bytes": args.upstream_model.stat().st_size,
        "llama_cli_sha256": _sha256(args.llama_cli),
        "llama_tokenize_sha256": _sha256(args.llama_tokenize),
        "execution_policy": "sequential child processes, exact prompt ID preflight, greedy, bf16 KV",
        "prompt_lengths": sorted(set(args.prompt_lengths)),
        "generation_tokens": args.generation_tokens,
        "samples": args.samples,
        "context_size": args.context_size,
        "effective_cpu_affinity": effective_cpus,
        "hardware_fingerprint_sha256": host_hardware["fingerprint_sha256"],
        "native_engine_backend": "packed-avx2-threaded",
        "native_engine_torch_threads": 1,
        "adaptive_profile_dir": str(args.adaptive_profile_dir.resolve()),
        "adaptive_profile_budget_seconds": 0,
        "temperature": 0.0,
        "seed": 1,
        "kv_cache_type": "bf16",
        "warmups_per_configuration": 1,
    }
    try:
        run_resumable_cases(
            root=ROOT,
            entrypoint=Path(__file__).resolve(),
            output=args.output,
            output_field="results",
            cases=cases,
            configuration=configuration,
            resume=args.resume,
            case_timeout=args.case_timeout,
            total_timeout=args.total_budget_seconds,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    report = json.loads(args.output.read_text(encoding="utf-8"))
    _annotate_text_comparisons(report)
    report["prompt_sequence_equivalence"] = {
        "exact_across_implementations": all(
            case["detail"]["prompt_token_sequences_equal"] for case in cases
        ),
        "classification": "exact"
        if all(case["detail"]["prompt_token_sequences_equal"] for case in cases)
        else "approximate",
        "differences": sorted(
            {case["detail"]["prompt_token_sequence_difference"] for case in cases}
        ),
    }
    report["comparison_summary"] = _summary(report)
    report["external_model"] = {
        "path": str(args.upstream_model),
        "sha256": configuration["upstream_model_sha256"],
        "artifact_bytes": configuration["upstream_model_bytes"],
        "upstream_revision": upstream_revision,
    }
    _atomic_write(args.output, report)
    statuses = report.get("qualification", {}).get("case_status", {}).values()
    counts = {}
    for status in statuses:
        counts[status.get("status", "unknown")] = (
            counts.get(status.get("status", "unknown"), 0) + 1
        )
    if args.json:
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "case_status_counts": counts,
                    "summary": report["comparison_summary"],
                },
                sort_keys=True,
            )
        )
    else:
        print(
            f"[External benchmark] {counts.get('completed', 0)}/{len(cases)} cases completed; "
            f"{counts.get('budget_exhausted', 0)} pending at budget boundary."
        )
        if args.debug:
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        print(f"[External benchmark] Report saved: {args.output}")
    return 0


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--worker-kind":
    raise SystemExit(_worker_main(sys.argv[1:]))
if __name__ == "__main__":
    raise SystemExit(main())
