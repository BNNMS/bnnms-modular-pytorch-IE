"""Opt-in operator scopes for the inference benchmark."""

from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import torch

from bananamilkshakes.core.foundation import Foundation
from bananamilkshakes.modules.lora import LoRA
from bananamilkshakes.modules.residual_swiglu import ResidualSwiGLU
from bananamilkshakes.runtime.inference import InferenceSession


def scoped(function, label, record_function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with record_function(label):
            return function(*args, **kwargs)

    return wrapped


def profile_decode(session, logits, timer, steps, greedy_steps):
    """One short, instrumented decode. Scopes overlap and add overhead."""
    from torch import profiler

    activities = [profiler.ProfilerActivity.CPU]
    if timer.device.type == "cuda":
        activities.append(profiler.ProfilerActivity.CUDA)
    targets = (
        (InferenceSession, "_model_signature", "diagnostic.model_signature"),
        (InferenceSession, "_score", "diagnostic.forward_dispatch_and_execution"),
        (Foundation, "forward_with_kv", "diagnostic.foundation_forward_inclusive"),
        (ResidualSwiGLU, "__call__", "diagnostic.adapter"),
        (LoRA, "__call__", "diagnostic.adapter"),
    )
    original_cat = torch.cat

    def cat(tensors, *args, **kwargs):
        # The foundation uses explicit dim=2 only for the two cache concatenations.
        if kwargs.get("dim") == 2:
            with profiler.record_function("diagnostic.kv_concat"):
                return original_cat(tensors, *args, **kwargs)
        return original_cat(tensors, *args, **kwargs)

    timer.sync()
    with ExitStack() as stack:
        for target, attribute, label in targets:
            wrapper = scoped(
                getattr(target, attribute), label, profiler.record_function
            )
            stack.enter_context(patch.object(target, attribute, wrapper))
        stack.enter_context(patch.object(torch, "cat", cat))
        capture = stack.enter_context(profiler.profile(activities=activities))
        with profiler.record_function("diagnostic.decode"):
            greedy_steps(session, logits, steps)
            timer.sync()
    return {
        event.key: {
            "calls": event.count,
            "cpu_total_us": event.cpu_time_total,
            "cpu_self_us": event.self_cpu_time_total,
            "device_total_us": event.device_time_total,
        }
        for event in capture.key_averages()
        if event.key.startswith("diagnostic.")
        or event.key in ("aten::item", "aten::_local_scalar_dense")
    }


def fingerprint_phases(state, timer, sample_phase, expected_digest):
    """Measure the canonical digest stages without changing runtime verification."""
    from hashlib import sha256

    from safetensors.torch import save

    ordered = sorted(state.items())

    def materialize_cpu():
        return [(name, tensor.detach().cpu().contiguous()) for name, tensor in ordered]

    cpu_tensors = materialize_cpu()

    def serialize():
        return [save({name: tensor}) for name, tensor in cpu_tensors]

    encoded = serialize()

    def hash_bytes():
        digest = sha256()
        for payload in encoded:
            digest.update(payload)
        return digest.hexdigest()

    if hash_bytes() != expected_digest:
        raise RuntimeError("Fingerprint diagnostic disagrees with the canonical digest")
    return {
        "tensor_count": len(ordered),
        "tensor_bytes": sum(t.numel() * t.element_size() for _, t in ordered),
        "serialized_bytes": sum(map(len, encoded)),
        "cpu_materialization_including_blocking_transfers": sample_phase(
            timer, materialize_cpu
        ),
        "cpu_serialization": sample_phase(timer, serialize),
        "sha256_serialized_bytes": sample_phase(timer, hash_bytes),
        "canonical_sha256": expected_digest,
    }


def validation_after_argmax(logits, vocab, timer, config, statistics):
    """Pair a safe argmax-only probe with argmax followed by the public range expression."""
    from time import perf_counter_ns

    scores = logits[:, -1]
    samples = {
        label: {"host_return": [], "completed_wall": []}
        for label in ("argmax", "argmax_and_range")
    }
    paired_delta = {"host_return": [], "completed_wall": []}
    for index in range(config.warmup + config.iterations):
        order = ("argmax", "argmax_and_range")
        if index % 2:
            order = order[::-1]
        trial = {}
        for label in order:
            timer.sync()
            start = perf_counter_ns()
            token = scores.argmax(dim=-1, keepdim=True)
            if (
                label == "argmax_and_range"
                and ((token < 0) | (token >= vocab)).any().item()
            ):
                raise RuntimeError("Argmax probe generated an out-of-range token")
            returned = perf_counter_ns()
            timer.sync()
            trial[label] = {
                "host_return": (returned - start) / 1e6,
                "completed_wall": (perf_counter_ns() - start) / 1e6,
            }
        if index >= config.warmup:
            for metric, deltas in paired_delta.items():
                for label in order:
                    samples[label][metric].append(trial[label][metric])
                deltas.append(
                    trial["argmax_and_range"][metric] - trial["argmax"][metric]
                )
    return {
        **{
            label: {metric: statistics(values) for metric, values in series.items()}
            for label, series in samples.items()
        },
        "paired_range_delta": {
            metric: statistics(values) for metric, values in paired_delta.items()
        },
    }


def paired_generation(public, engine, timer, config, statistics):
    """Compare two fully validated generation APIs with alternating trial order."""
    operations = {"public_prefill_decode": public, "session_generate": engine}
    names = tuple(operations)
    wall = {name: [] for name in names}
    stream = {name: [] for name in names}
    for index in range(config.warmup + config.iterations):
        for name in names if index % 2 == 0 else reversed(names):
            _, elapsed, interval = timer.measure(operations[name], use_events=True)
            if index >= config.warmup:
                wall[name].append(elapsed)
                if interval is not None:
                    stream[name].append(interval)
    return {
        name: {
            "wall": statistics(wall[name], config.decode_tokens),
            **(
                {"device_stream_interval": statistics(stream[name])}
                if stream[name]
                else {}
            ),
        }
        for name in names
    }
