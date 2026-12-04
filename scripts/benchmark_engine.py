"""Measure a locally supplied BananaMilkShakes foundation and adapters."""

import argparse
import json
import math
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median, pstdev
from time import perf_counter_ns

import torch

import bananamilkshakes
from bananamilkshakes.core.foundation_checkpoint import (
    load_foundation,
    state_fingerprint,
)
from bananamilkshakes.runtime.inference import InferenceSession

if __package__:
    from .execution_diagnostics import (
        fingerprint_phases,
        paired_generation,
        profile_decode,
        validation_after_argmax,
    )
    from .verify_rocm import select_device as select_runtime_device
else:
    from execution_diagnostics import (
        fingerprint_phases,
        paired_generation,
        profile_decode,
        validation_after_argmax,
    )
    from verify_rocm import select_device as select_runtime_device

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "benchmark-results"
REFERENCE = ROOT / "reference"
BASE = REFERENCE / "bmte_foundation" / "control-5901.safetensors"
TOKENIZER = BASE.with_name("tokenizers.json")
RESIDUAL = REFERENCE / "bmte_residual_v1"
LORA = REFERENCE / "bmte_lora_v1"
RESIDUAL_CHECKPOINT = RESIDUAL / "module-7303-descending-40.safetensors"
LORA_MANIFEST = LORA / "module.json"
MODES = ("foundation", "residual", "lora")


@dataclass(frozen=True)
class Config:
    prefill_lengths: tuple[int, ...] = (1, 8, 32, 64, 96)
    prefix_length: int = 16
    decode_tokens: int = 8
    warmup: int = 2
    iterations: int = 5
    seed: int = 19
    sessions: int = 3
    mode: str = "all"

    def validate(self, context):
        if (
            not self.prefill_lengths
            or any(length < 1 or length > context for length in self.prefill_lengths)
            or len(set(self.prefill_lengths)) != len(self.prefill_lengths)
        ):
            raise ValueError(f"Prefill lengths must be unique and within 1–{context}")
        if (
            self.prefix_length < 1
            or self.decode_tokens < 1
            or self.prefix_length + self.decode_tokens > context
        ):
            raise ValueError(
                f"Prefix and decode lengths must be positive and fit within {context} tokens"
            )
        if self.iterations < 1 or self.warmup < 0 or self.sessions < 1:
            raise ValueError(
                "Iterations and sessions must be positive, and warmup must be nonnegative"
            )
        if self.mode not in (*MODES, "all"):
            raise ValueError("Unknown benchmark mode")


def token_inputs(seed, context, vocab_size, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(vocab_size, (1, context), generator=generator).to(device)


def statistics(samples, tokens=None):
    ordered = sorted(samples)
    mean = fmean(ordered)
    result = {
        "samples": len(ordered),
        "median_ms": median(ordered),
        "mean_ms": mean,
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "stddev_ms": pstdev(ordered),
    }
    if tokens is not None:
        result["tokens_per_second"] = tokens * 1000 / mean
    return result


def select_device(name):
    return select_runtime_device(name)


class Timer:
    def __init__(self, device):
        self.device = device

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def measure(self, operation, *, use_events=False):
        self.sync()
        start_event = end_event = None
        if use_events and self.device.type == "cuda":
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start_event.record(stream)
        start = perf_counter_ns()
        value = operation()
        if end_event is not None:
            end_event.record(stream)
        self.sync()
        wall_ms = (perf_counter_ns() - start) / 1e6
        event_ms = None if start_event is None else start_event.elapsed_time(end_event)
        return value, wall_ms, event_ms

    def memory(self):
        self.sync()
        rss = process_rss()
        stats = {"rss_bytes": rss}
        if self.device.type == "cuda":
            stats.update(
                allocated_bytes=torch.cuda.memory_allocated(self.device),
                reserved_bytes=torch.cuda.memory_reserved(self.device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            )
        return stats

    def reset_peak(self):
        if self.device.type == "cuda":
            self.sync()
            torch.cuda.reset_peak_memory_stats(self.device)


def process_rss():
    for path, field in (
        (Path("/proc/self/smaps_rollup"), "Rss:"),
        (Path("/proc/self/status"), "VmRSS:"),
    ):
        try:
            for line in path.read_text().splitlines():
                if line.startswith(field):
                    return int(line.split()[1]) * 1024
        except OSError:
            continue
    return None


def sample(timer, config, operation, setup=None, *, events=False, tokens=None):
    wall, device = [], []
    for index in range(config.warmup + config.iterations):
        if setup is not None:
            setup()
        value, elapsed, interval = timer.measure(
            operation, use_events=events and index >= config.warmup
        )
        del value
        if index >= config.warmup:
            wall.append(elapsed)
            if interval is not None:
                device.append(interval)
    result = {"wall": statistics(wall, tokens)}
    if device:
        result["device_stream_interval"] = statistics(device)
    return result


def install(session, mode):
    if mode == "residual":
        metadata = json.loads((RESIDUAL / "provenance.json").read_text())
        return session.load_adapter(
            "residual",
            RESIDUAL_CHECKPOINT,
            expected_tokenizer_sha256=metadata["tokenizer_sha256"],
        )
    return session.load_adapter("lora", LORA_MANIFEST)


def new_session(model):
    return InferenceSession(model, tokenizer_path=TOKENIZER)


def tensor_bytes(model):
    return sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )


def cache_bytes(model, length):
    return (
        2
        * model.config.layers
        * model.config.width
        * length
        * model.embedding.weight.element_size()
    )


def adapter_bytes(info, model):
    if info is None:
        return 0
    width = model.config.width
    count = 3 * info.hidden_width if info.kind == "residual-swiglu" else 2 * info.rank
    return len(info.sites) * width * count * model.embedding.weight.element_size()


def lifecycle(timer, config, model, tokens, modes):
    measurements, infos = {}, {}
    session = new_session(model)
    try:
        for mode in modes:
            if mode == "foundation":
                continue

            def load(mode=mode):
                temporary = new_session(model)
                try:
                    return timer.measure(partial(install, temporary, mode))
                finally:
                    temporary.close()

            _, elapsed, _ = load()
            loads = [load()[1] for _ in range(config.warmup + config.iterations)]
            info = install(session, mode)
            infos[mode] = info
            session.attach_adapter(mode)
            branches = session._adapters._installed[mode][1]
            _, first_activation, _ = timer.measure(session.activate_adapter)
            measurements[mode] = {
                "first_activation_of_prepared_attachment_ms": first_activation,
                "branch_device_preparation_only": sample(
                    timer,
                    config,
                    partial(prepare_branches, branches, timer.device),
                    events=True,
                ),
                "first_artifact_load_this_run_ms": elapsed,
                "repeat_artifact_load_fresh_registry": statistics(
                    loads[config.warmup :]
                ),
                "attach_including_fingerprint_and_device_preparation": sample(
                    timer,
                    config,
                    partial(session.attach_adapter, mode),
                    session.detach_adapter,
                ),
                "activation_of_prepared_attachment": sample(
                    timer,
                    config,
                    session.activate_adapter,
                    session.deactivate_adapter,
                ),
                "deactivation": sample(
                    timer, config, session.deactivate_adapter, session.activate_adapter
                ),
                "active_detachment": sample(
                    timer,
                    config,
                    session.detach_adapter,
                    partial(session.activate_adapter, mode),
                ),
            }
            session.activate_adapter(mode)
            session.prefill(tokens)
            session.deactivate_adapter()
            metrics = measurements[mode]
            metrics["first_prefill_after_invalidation"] = sample(
                timer,
                config,
                lambda: session.prefill(tokens),
                partial(invalidate_for_prefill, session, mode),
                tokens=tokens.size(1),
            )
            session.detach_adapter()
        if len(infos) == 2:
            for source, target in (("residual", "lora"), ("lora", "residual")):
                session.activate_adapter(source)
                session.prefill(tokens)
                measurements[f"{source}_to_{target}"] = sample(
                    timer,
                    config,
                    partial(session.activate_adapter, target),
                    partial(stage_switch, session, source, tokens),
                )
    finally:
        session.close()
    return measurements, infos


def prepare_branches(branches, device):
    # Match the staging expression in AdapterRegistry without its fingerprint validation.
    return {site: branch.to(device) for site, branch in branches.items()}


def invalidate_for_prefill(session, mode):
    session.deactivate_adapter()
    session.activate_adapter(mode)


def stage_switch(session, mode, tokens):
    session.activate_adapter(mode)
    session.prefill(tokens)


def greedy_steps(session, logits, count):
    for _ in range(count):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        logits = session.decode(token)
    return logits


def benchmark_mode(timer, config, model, tokens, mode):
    session = new_session(model)
    try:
        if mode != "foundation":
            install(session, mode)
            session.activate_adapter(mode)
        timer.reset_peak()
        before = timer.memory()
        prefill = {
            str(length): sample(
                timer,
                config,
                partial(session.prefill, tokens[:, :length]),
                session.reset,
                events=True,
                tokens=length,
            )
            for length in config.prefill_lengths
        }
        prefix = tokens[:, : config.prefix_length]
        wall, events = [], []
        for index in range(config.warmup + config.iterations):
            logits = session.prefill(prefix)
            for _ in range(config.decode_tokens):
                logits, elapsed, interval = timer.measure(
                    partial(greedy_steps, session, logits, 1),
                    use_events=index >= config.warmup,
                )
                if index >= config.warmup:
                    wall.append(elapsed)
                    if interval is not None:
                        events.append(interval)
        final_length = session.cached_length
        populated = timer.memory()
        decode = {"wall": statistics(wall, tokens=1)}
        if events:
            decode["device_stream_interval"] = statistics(events)

        def setup():
            nonlocal logits
            logits = session.prefill(prefix)

        aggregate = sample(
            timer,
            config,
            lambda: greedy_steps(session, logits, config.decode_tokens),
            setup,
            events=True,
            tokens=config.decode_tokens,
        )
    finally:
        session.close()
    logits = None
    return {
        "prefill": prefill,
        "decode_greedy_step": decode,
        "decode_greedy_sequence": aggregate,
        "memory": {
            "after_activation_before_prefill": before,
            "after_decode": populated,
            "after_close": timer.memory(),
            "final_cache_tensor_bytes": cache_bytes(model, final_length),
            "max_prefill_cache_tensor_bytes": cache_bytes(
                model, max(config.prefill_lengths)
            ),
            "cache_length": final_length,
            "decode_prefix_kv_bytes_copied_per_sequence_estimate": sum(
                cache_bytes(model, length)
                for length in range(config.prefix_length, final_length)
            ),
        },
    }


def session_scaling(timer, config, model, tokens, modes, infos):
    prefix = tokens[:, : config.prefix_length]
    return [
        benchmark_session_group(timer, config, model, prefix, modes, infos, count)
        for count in sorted({1, config.sessions})
    ]


def benchmark_session_group(timer, config, model, prefix, modes, infos, count):
    timer.reset_peak()
    before = timer.memory()
    sessions = []
    configurations = [modes[index % len(modes)] for index in range(count)]
    positions = []
    try:
        for mode in configurations:
            session = new_session(model)
            sessions.append(session)
            if mode != "foundation":
                install(session, mode)
                session.activate_adapter(mode)
        installed = timer.memory()

        def setup():
            positions[:] = [session.prefill(prefix) for session in sessions]

        def interleave():
            for _ in range(config.decode_tokens):
                for index, session in enumerate(sessions):
                    token = positions[index][:, -1].argmax(dim=-1, keepdim=True)
                    positions[index] = session.decode(token)

        latency = sample(
            timer,
            config,
            interleave,
            setup,
            events=True,
            tokens=count * config.decode_tokens,
        )
        populated = timer.memory()
        final_lengths = [session.cached_length for session in sessions]
        shared = all(session._model is model for session in sessions)
    finally:
        positions.clear()
        for session in sessions:
            session.close()
    return {
        "session_count": count,
        "configurations": configurations,
        "shared_foundation_instance": shared,
        "latency_per_interleaved_round": latency,
        "memory": {
            "before_sessions": before,
            "after_adapter_setup": installed,
            "with_populated_caches": populated,
            "after_close": timer.memory(),
            "cache_tensor_bytes_by_session": [
                cache_bytes(model, length) for length in final_lengths
            ],
            "installed_cpu_adapter_tensor_bytes": sum(
                adapter_bytes(infos.get(mode), model) for mode in configurations
            ),
            "active_gpu_adapter_tensor_bytes": sum(
                adapter_bytes(infos.get(mode), model) for mode in configurations
            )
            if timer.device.type == "cuda"
            else 0,
        },
    }


def profile_operations(timer, config, model, tokens, mode, trace_prefix=None):
    from torch import profiler

    activities = [profiler.ProfilerActivity.CPU]
    if timer.device.type == "cuda":
        activities.append(profiler.ProfilerActivity.CUDA)
    session = new_session(model)
    try:
        if mode != "foundation":
            install(session, mode)
            session.activate_adapter(mode)
        length = max(config.prefill_lengths)
        prefix = tokens[:, : config.prefix_length]
        steps = min(config.decode_tokens, 3)
        session.prefill(tokens[:, :length])
        greedy_steps(session, session.prefill(prefix), steps)
        output = {"mode": mode, "prefill_length": length, "decode_steps": steps}
        for name in ("prefill", "decode"):
            logits = session.prefill(prefix) if name == "decode" else None
            if name == "prefill":
                session.reset()
            timer.sync()
            with (
                profiler.profile(activities=activities, profile_memory=True) as capture,
                profiler.record_function(f"engine_{name}"),
            ):
                if name == "prefill":
                    session.prefill(tokens[:, :length])
                else:
                    greedy_steps(session, logits, steps)
                timer.sync()
            events = capture.key_averages()
            by_cpu = sorted(events, key=lambda op: op.self_cpu_time_total, reverse=True)
            selected = [*by_cpu[:10]]
            if timer.device.type == "cuda":
                by_device = sorted(
                    events, key=lambda op: op.self_device_time_total, reverse=True
                )
                selected.extend(op for op in by_device[:10] if op not in selected)
            for op in events:
                if (
                    op.key in {"aten::cat", "aten::item", "aten::_local_scalar_dense"}
                    and op not in selected
                ):
                    selected.append(op)
            output[name] = [
                {
                    "operation": op.key,
                    "calls": op.count,
                    "self_cpu_us": op.self_cpu_time_total,
                    "self_device_us": op.self_device_time_total,
                    "self_cpu_memory_bytes": op.self_cpu_memory_usage,
                    "self_device_memory_bytes": op.self_device_memory_usage,
                }
                for op in selected
            ]
            if name == "decode":
                # RoPE calls torch.stack, which also lowers to aten::cat.
                kv_cats = [
                    op
                    for op in capture.events()
                    if op.name == "aten::cat"
                    and op.cpu_parent is not None
                    and op.cpu_parent.name == "engine_decode"
                ]
                output["decode_kv_concatenation"] = {
                    "calls": len(kv_cats),
                    "self_cpu_us": sum(op.self_cpu_time_total for op in kv_cats),
                    "self_device_us": sum(op.self_device_time_total for op in kv_cats),
                    "self_cpu_memory_bytes": sum(
                        op.self_cpu_memory_usage for op in kv_cats
                    ),
                    "self_device_memory_bytes": sum(
                        op.self_device_memory_usage for op in kv_cats
                    ),
                }
            if trace_prefix is not None:
                trace = trace_prefix.with_name(f"{trace_prefix.name}-{name}.trace.json")
                capture.export_chrome_trace(str(trace))
                output[f"{name}_trace"] = str(trace.relative_to(ROOT))
        return output
    finally:
        session.close()


def source_fingerprint():
    digest = sha256()
    engine = Path(bananamilkshakes.__file__).resolve().parent
    for path in sorted(engine.rglob("*.py")):
        digest.update(
            f"src/bananamilkshakes/{path.relative_to(engine)}".encode() + b"\0"
        )
        digest.update(sha256(path.read_bytes()).digest())
    for name in ("benchmark_engine.py", "execution_diagnostics.py", "verify_rocm.py"):
        digest.update(name.encode() + b"\0")
        digest.update(sha256((ROOT / "scripts" / name).read_bytes()).digest())
    return digest.hexdigest()


def diagnostic_costs(timer, config, model, tokens, mode):
    session = new_session(model)
    prefix = tokens[:, : config.prefix_length]
    single = tokens[:, :1]
    state = model.state_dict()
    vocab = model.config.vocab_size

    def token_range_check(inputs):
        return ((inputs < 0) | (inputs >= vocab)).any().item()

    def range_reduction(inputs):
        return ((inputs < 0) | (inputs >= vocab)).any()

    predicate = range_reduction(single)
    try:
        output = {
            "mode": mode,
            "validation_range_check_one_token": sample(
                timer, config, partial(token_range_check, single), events=True
            ),
            "validation_range_check_prefix": sample(
                timer, config, partial(token_range_check, prefix), events=True
            ),
            "range_reduction_without_host_read": sample(
                timer, config, partial(range_reduction, single), events=True
            ),
            "scalar_read_of_ready_predicate": sample(
                timer, config, predicate.item, events=True
            ),
            "canonical_fingerprint": sample(
                timer, config, partial(state_fingerprint, state)
            ),
            "model_signature": sample(timer, config, session._model_signature),
            "scope_notes": (
                "Profiler scopes overlap and add overhead. Foundation includes adapter and KV scopes. "
                "Forward dispatch self CPU time is instrumented host work, not completed GPU execution. "
                "Standalone costs use synchronized wall clock and GPU stream events when requested. "
                "Activation and device preparation are reported under lifecycle."
            ),
        }
        output["fingerprint_phases"] = fingerprint_phases(
            state,
            timer,
            lambda timer, op: sample(timer, config, op),
            state_fingerprint(state),
        )
        if mode != "foundation":
            install(session, mode)
            session.activate_adapter(mode)

        def public_greedy():
            logits = session.prefill(prefix)
            sequence = [prefix]
            for _ in range(config.decode_tokens):
                token = logits[:, -1].argmax(dim=-1, keepdim=True)
                sequence.append(token)
                logits = session.decode(token)
            return torch.cat(sequence, dim=1)

        def engine_greedy():
            return session.generate(prefix, config.decode_tokens)

        if not torch.equal(public_greedy(), engine_greedy()):
            raise RuntimeError("Public greedy loop disagrees with session.generate")
        output["validated_generation_pair"] = paired_generation(
            public_greedy, engine_greedy, timer, config, statistics
        )
        steps = min(config.decode_tokens, 3)
        logits = session.prefill(prefix)
        output["validation_after_argmax"] = validation_after_argmax(
            logits, vocab, timer, config, statistics
        )
        greedy_steps(session, logits, steps)
        logits = session.prefill(prefix)
        _, ordinary_ms, _ = timer.measure(partial(greedy_steps, session, logits, steps))
        logits = session.prefill(prefix)
        try:
            scopes, instrumented_ms, _ = timer.measure(
                partial(profile_decode, session, logits, timer, steps, greedy_steps)
            )
            output.update(
                operator_scopes=scopes,
                decode_steps=steps,
                single_uninstrumented_decode_ms=ordinary_ms,
                single_instrumented_with_profiler_setup_ms=instrumented_ms,
            )
        except (ImportError, RuntimeError, AssertionError) as error:
            output["scope_profiler_unavailable"] = f"{type(error).__name__}: {error}"
        return output
    finally:
        session.close()


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    except (OSError, FileNotFoundError):
        pass
    return platform.processor() or platform.machine()


def run(config, device, *, profile_mode=None, trace_prefix=None, diagnose_mode=None):
    config.validate(96)
    timer = Timer(device)
    process_before = timer.memory()
    model = load_foundation(BASE, device=device)
    config.validate(model.config.max_seq_len)
    after_foundation = timer.memory()
    fingerprint = state_fingerprint(model.state_dict())
    modes = MODES if config.mode == "all" else (config.mode,)
    cpu_tokens = token_inputs(
        config.seed, model.config.max_seq_len, model.config.vocab_size, "cpu"
    )
    input_sha256 = sha256(
        bytes(cpu_tokens.view(torch.uint8).flatten().tolist())
    ).hexdigest()
    tokens = cpu_tokens.to(device)
    lifecycle_results, infos = lifecycle(
        timer, config, model, tokens[:, : config.prefix_length], modes
    )
    results = {
        mode: benchmark_mode(timer, config, model, tokens, mode) for mode in modes
    }
    if "foundation" in results:
        base_decode = results["foundation"]["decode_greedy_step"]["wall"]["median_ms"]
        for result in results.values():
            median_ms = result["decode_greedy_step"]["wall"]["median_ms"]
            result["decode_median_overhead_vs_foundation_percent"] = (
                median_ms / base_decode - 1
            ) * 100

    output = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "engine_source_sha256": source_fingerprint(),
        "environment": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "hip": torch.version.hip,
            "cuda": torch.version.cuda,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else cpu_name(),
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
            "gpu_visible": torch.cuda.is_available(),
            "limitations": [
                "Sequential interleaving only",
                "Process RSS includes libraries and allocator retention",
                "Artifact first-load samples do not control the OS page cache",
                *([] if device.type == "cuda" else ["GPU performance not measured"]),
            ],
        },
        "config": asdict(config),
        "input_tokens_sha256": input_sha256,
        "foundation": {
            "architecture": "bnnms-decoder-v1",
            "config": asdict(model.config),
            "canonical_state_sha256": fingerprint,
            "checkpoint_sha256": sha256(BASE.read_bytes()).hexdigest(),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "tensor_bytes": tensor_bytes(model),
            "dtype": str(model.embedding.weight.dtype),
            "batch_size_per_session": 1,
        },
        "adapters": {
            mode: {**asdict(info), "tensor_bytes": adapter_bytes(info, model)}
            for mode, info in infos.items()
        },
        "timing": {
            "wall": "perf_counter_ns; accelerator backends synchronize before and after; event-enabled wall samples include end-event enqueue",
            "device": "PyTorch CUDA/HIP events, stream interval including host launch gaps"
            if device.type == "cuda"
            else None,
            "throughput": "total tokens / sum of timed wall durations",
            "p95": "nearest rank",
            "stddev": "population",
            "decode": "greedy argmax and cached decode; prefix initialization excluded",
        },
        "memory": {"before_model": process_before, "after_model": after_foundation},
        "inference": results,
        "lifecycle": lifecycle_results,
        "session_scaling": session_scaling(timer, config, model, tokens, modes, infos),
    }
    if profile_mode is not None:
        try:
            output["profile"] = profile_operations(
                timer, config, model, tokens, profile_mode, trace_prefix
            )
        except (ImportError, RuntimeError, AssertionError) as error:
            output["profile"] = {"unavailable": f"{type(error).__name__}: {error}"}
    if diagnose_mode is not None:
        output["diagnostics"] = diagnostic_costs(
            timer, config, model, tokens, diagnose_mode
        )
    if state_fingerprint(model.state_dict()) != fingerprint:
        raise RuntimeError("Foundation weights changed during benchmarking")
    output["foundation"]["weights_unchanged"] = True
    output["memory"]["after_sessions_closed"] = timer.memory()
    return output


def summary(report):
    env = report["environment"]
    lines = [
        f"IE-005 benchmark · {env['device']} ({env['device_name']}) · PyTorch {env['pytorch']}",
        "Mode         Prefill median (ms by length)              Decode median / P95 (ms)  Output tok/s",
    ]
    for mode, result in report["inference"].items():
        prefill = " ".join(
            f"{length}:{data['wall']['median_ms']:.3f}"
            for length, data in result["prefill"].items()
        )
        step = result["decode_greedy_step"]["wall"]
        aggregate = result["decode_greedy_sequence"]["wall"]
        lines.append(
            f"{mode:<12} {prefill:<43} {step['median_ms']:>7.3f} / {step['p95_ms']:<7.3f} {aggregate['tokens_per_second']:>10.1f}"
        )
    for row in report["session_scaling"]:
        wall = row["latency_per_interleaved_round"]["wall"]
        cache_bytes_total = sum(row["memory"]["cache_tensor_bytes_by_session"])
        lines.append(
            f"{row['session_count']} sequential sessions · {wall['tokens_per_second']:.1f} aggregate tok/s · {cache_bytes_total:,} KV bytes"
        )
    return "\n".join(lines) + "\n"


def output_path(path):
    path = Path(path).resolve()
    if (
        path.suffix != ".json"
        or not path.is_relative_to(OUTPUT_DIR.resolve())
        or not path.is_relative_to(ROOT)
    ):
        raise ValueError("Output must be a .json file under benchmark-results/")
    return path


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with path.with_suffix(".txt").open("x", encoding="utf-8") as stream:
        stream.write(summary(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "rocm"), default="cpu")
    parser.add_argument("--mode", choices=(*MODES, "all"), default="all")
    parser.add_argument(
        "--prefill-lengths", nargs="+", type=int, default=Config.prefill_lengths
    )
    parser.add_argument("--prefix-length", type=int, default=Config.prefix_length)
    parser.add_argument("--decode-tokens", type=int, default=Config.decode_tokens)
    parser.add_argument("--warmup", type=int, default=Config.warmup)
    parser.add_argument("--iterations", type=int, default=Config.iterations)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--sessions", type=int, default=Config.sessions)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile", choices=MODES, help="profile one mode in separate short runs"
    )
    parser.add_argument(
        "--diagnose",
        choices=MODES,
        help="time validation and identity and add short decode scopes",
    )
    parser.add_argument(
        "--trace", action="store_true", help="export short profiler traces"
    )
    args = parser.parse_args()
    config = Config(
        tuple(args.prefill_lengths),
        args.prefix_length,
        args.decode_tokens,
        args.warmup,
        args.iterations,
        args.seed,
        args.sessions,
        args.mode,
    )
    try:
        config.validate(96)
        if args.threads < 1 or (args.trace and args.profile is None):
            raise ValueError("Threads must be positive and --trace requires --profile")
        default = OUTPUT_DIR / datetime.now(UTC).strftime(
            f"{args.device}-%Y%m%dT%H%M%S%fZ.json"
        )
        path = output_path(args.output or default)
        if path.exists() or path.with_suffix(".txt").exists():
            raise ValueError("Benchmark output already exists")
    except ValueError as error:
        parser.error(str(error))
    device = select_device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    trace_prefix = path.with_suffix("") if args.trace else None
    if trace_prefix is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        for phase in ("prefill", "decode"):
            if trace_prefix.with_name(
                f"{trace_prefix.name}-{phase}.trace.json"
            ).exists():
                parser.error("Benchmark trace already exists")
    report = run(
        config,
        device,
        profile_mode=args.profile,
        trace_prefix=trace_prefix,
        diagnose_mode=args.diagnose,
    )
    write_report(path, report)
    print(summary(report), end="")
    print(
        f"Saved {path.relative_to(ROOT)} and {path.with_suffix('.txt').relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
