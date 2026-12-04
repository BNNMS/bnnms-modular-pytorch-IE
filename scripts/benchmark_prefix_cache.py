"""Bounded end-to-end CPU qualification for local prefix-cache reuse.

This standalone harness composes the public model, TransformerSnapshotCodec,
PrefixCache, and PrefixLease APIs. It does not inspect InferenceSession state or
connect to the scheduler. Token histories are deterministic synthetic patterns,
not representative real coding-agent traffic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import signal
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from bananamilkshakes.core.bitnet import (
    ARCHITECTURE as BITNET_ARCHITECTURE,
)
from bananamilkshakes.core.bitnet import HF_REVISION as BITNET_REVISION
from bananamilkshakes.core.bitnet import (
    BitLinear,
    BitNetConfig,
    BitNetModel,
    load_bitnet,
)
from bananamilkshakes.core.foundation import ARCHITECTURE as FOUNDATION_ARCHITECTURE
from bananamilkshakes.core.foundation_checkpoint import load_foundation
from bananamilkshakes.runtime.prefix_cache import (
    CompatibilityIdentity,
    InsertResult,
    MemoryBudget,
    MemoryUsage,
    PrefixCache,
)
from bananamilkshakes.runtime.transformer_snapshot import (
    TRANSFORMER_STATE_FORMAT,
    TransformerInferenceState,
    TransformerSnapshotCodec,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOUNDATION_CHECKPOINT = (
    ROOT / "reference" / "bmte_foundation" / "control-5901.safetensors"
)
DEFAULT_BITNET_DIRECTORY = ROOT / ".cache" / "bitnet" / BITNET_REVISION
DEFAULT_REPORT_ROOT = ROOT / "benchmark-results" / "ie-026b2"
DEFAULT_PREFIX_LENGTHS = (32, 128, 512, 1024)
DEFAULT_SUFFIX_LENGTHS = (0, 1, 4, 16, 64)


@dataclass(frozen=True)
class RequestOutcome:
    mode: str
    matched_tokens: int
    processed_suffix_tokens: int
    logits: Tensor
    state: TransformerInferenceState
    first_token_id: int
    insert_result: InsertResult | None
    timings_seconds: dict[str, float]
    consumer_fork_bytes: MemoryUsage
    cache_owned_bytes: MemoryUsage


@dataclass(frozen=True)
class LoadedModel:
    name: str
    architecture: str
    model_revision: str
    source: str
    model: Any

    @property
    def config(self):
        return self.model.config

    @property
    def max_seq_len(self) -> int:
        return self.model.config.max_seq_len

    @property
    def vocab_size(self) -> int:
        return self.model.config.vocab_size


class TimedCodec:
    """Transparent codec decorator for callback timing in this harness."""

    def __init__(self, codec: TransformerSnapshotCodec):
        self._codec = codec
        self.identity = codec.identity
        self.callback_seconds = {
            "reservation": 0.0,
            "capture": 0.0,
            "accounted": 0.0,
            "fork": 0.0,
            "release": 0.0,
        }

    @property
    def layout(self) -> str:
        return self._codec.layout

    def _call(self, name, callback, *args):
        started = time.perf_counter()
        try:
            return callback(*args)
        finally:
            self.callback_seconds[name] += time.perf_counter() - started

    def reservation_bytes(self, state):
        return self._call("reservation", self._codec.reservation_bytes, state)

    def capture(self, state):
        return self._call("capture", self._codec.capture, state)

    def accounted_bytes(self, snapshot):
        return self._call("accounted", self._codec.accounted_bytes, snapshot)

    def fork(self, snapshot):
        return self._call("fork", self._codec.fork, snapshot)

    def release(self, snapshot):
        return self._call("release", self._codec.release, snapshot)

    def metadata(self, snapshot):
        return self._codec.metadata(snapshot)


def _snapshot_identity(
    model: LoadedModel,
    *,
    security_namespace: str,
    adapter_identity: str | None = None,
    adapter_revision: str | None = None,
) -> tuple[CompatibilityIdentity, TransformerSnapshotCodec]:
    config = model.config
    if model.architecture == FOUNDATION_ARCHITECTURE:
        query_heads = kv_heads = config.heads
        head_dim = config.width // config.heads
        layer_count = config.layers
        weight = model.model.embedding.weight
        positional = "rotary-base-10000-v1"
    else:
        query_heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        layer_count = config.layers
        weight = model.model.embed_tokens.weight
        positional = f"rope-theta-{config.rope_theta}-v1"
    layout = TransformerSnapshotCodec.layout_id(
        model.architecture,
        layer_count,
        query_heads,
        kv_heads,
        head_dim,
        config.vocab_size,
        config.max_seq_len,
        weight.dtype,
    )
    identity = CompatibilityIdentity(
        residency_id=f"ie026b2-{model.name}",
        model_revision=model.model_revision,
        adapter_identity=adapter_identity,
        adapter_revision=adapter_revision,
        execution_backend="reference",
        placement=str(weight.device),
        state_format=TRANSFORMER_STATE_FORMAT,
        state_layout=layout,
        positional_config=positional,
        security_namespace=security_namespace,
    )
    codec = TransformerSnapshotCodec(
        identity,
        architecture=model.architecture,
        layer_count=layer_count,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=config.vocab_size,
        dtype=weight.dtype,
        device=weight.device,
        max_seq_len=config.max_seq_len,
    )
    return identity, codec


def _storage_usage(state: TransformerInferenceState) -> MemoryUsage:
    """Count unique consumer-owned tensor storages, including final logits."""
    seen: set[tuple[str, int | None, int]] = set()
    cpu_bytes = gpu_bytes = 0
    tensors = [tensor for layer in state.layers for tensor in layer]
    tensors.append(state.final_position_logits)
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (tensor.device.type, tensor.device.index, storage.data_ptr())
        if key in seen:
            continue
        seen.add(key)
        if tensor.device.type == "cpu":
            cpu_bytes += storage.nbytes()
        elif tensor.device.type == "cuda":
            gpu_bytes += storage.nbytes()
        else:
            raise ValueError(f"Unsupported device category: {tensor.device.type}")
    return MemoryUsage(cpu_bytes, gpu_bytes)


def _build_foundation(checkpoint: Path) -> LoadedModel:
    model = load_foundation(checkpoint, device="cpu").eval()
    return LoadedModel(
        name="foundation-control-5901",
        architecture=FOUNDATION_ARCHITECTURE,
        model_revision="foundation-control-5901-local-reference",
        source=str(checkpoint.resolve()),
        model=model,
    )


def _pack_ternary(weights: Tensor) -> Tensor:
    values = (weights + 1).to(torch.uint8)
    rows = values.shape[0] // 4
    packed = torch.zeros((rows, values.shape[1]), dtype=torch.uint8)
    for index in range(4):
        packed |= values[index * rows : (index + 1) * rows] << (2 * index)
    return packed


def _build_bitnet_fixture() -> LoadedModel:
    config = BitNetConfig(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=12,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(280221)
        model = BitNetModel(config).eval()
        generator = torch.Generator().manual_seed(280222)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, BitLinear):
                    ternary = torch.randint(
                        -1,
                        2,
                        (module.out_features, module.in_features),
                        generator=generator,
                        dtype=torch.int8,
                    )
                    module.weight.copy_(_pack_ternary(ternary))
                    module.weight_scale.fill_(0.75)
    return LoadedModel(
        name="bitnet-small-synthetic-fixture",
        architecture=BITNET_ARCHITECTURE,
        model_revision="bitnet-ie026b2-deterministic-fixture-r1",
        source="synthetic-small-cpu-fixture",
        model=model,
    )


def discover_local_bitnet_checkpoint(root: Path = ROOT) -> Path | None:
    """Return the known pinned local cache path if its weights exist."""
    directory = root / ".cache" / "bitnet" / BITNET_REVISION
    weights = directory / "model.safetensors"
    if weights.is_file():
        return directory
    return None


def _load_models(args) -> list[LoadedModel]:
    models = []
    for name in args.models:
        if name == "foundation":
            checkpoint = args.foundation_checkpoint
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Foundation checkpoint not found: {checkpoint}"
                )
            models.append(_build_foundation(checkpoint))
        elif name == "bitnet-fixture":
            models.append(_build_bitnet_fixture())
        else:
            checkpoint = args.bitnet_checkpoint or discover_local_bitnet_checkpoint()
            if checkpoint is None:
                raise FileNotFoundError(
                    "Pinned BitNet checkpoint was not found. Checked "
                    f"{DEFAULT_BITNET_DIRECTORY}. No download is attempted."
                )
            weights = (
                checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
            )
            if not weights.is_file():
                raise FileNotFoundError(f"BitNet weights not found: {weights}")
            # The repository loader verifies the pinned local artifact and does not download.
            model = load_bitnet(checkpoint, device="cpu", backend="reference")
            models.append(
                LoadedModel(
                    name="bitnet-b158-2b-4t",
                    architecture=BITNET_ARCHITECTURE,
                    model_revision=BITNET_REVISION,
                    source=str(checkpoint.resolve()),
                    model=model.eval(),
                )
            )
    return models


def _select_cases(prefix_lengths, suffix_lengths, context_limit, max_cases):
    candidates = [
        (prefix, suffix)
        for prefix in prefix_lengths
        for suffix in suffix_lengths
        if prefix >= 1 and suffix >= 0 and prefix + suffix <= context_limit
    ]
    skipped = [
        (prefix, suffix)
        for prefix in prefix_lengths
        for suffix in suffix_lengths
        if prefix < 1 or suffix < 0 or prefix + suffix > context_limit
    ]
    if len(candidates) <= max_cases:
        return candidates, skipped

    selected: list[tuple[int, int]] = []
    remaining = list(candidates)
    covered_prefixes: set[int] = set()
    covered_suffixes: set[int] = set()
    while remaining and len(selected) < max_cases:
        best = max(
            remaining,
            key=lambda item: (
                int(item[0] not in covered_prefixes)
                + int(item[1] not in covered_suffixes),
                int(item[1] == 0 and not any(s == 0 for _, s in selected)),
                -candidates.index(item),
            ),
        )
        selected.append(best)
        remaining.remove(best)
        covered_prefixes.add(best[0])
        covered_suffixes.add(best[1])
    return selected, skipped


def _measure_median(
    function, repeats: int, warmups: int
) -> tuple[float, float, list[float]]:
    samples = []
    with torch.inference_mode():
        for _ in range(warmups):
            function()
        for _ in range(repeats):
            started = time.perf_counter()
            function()
            samples.append(time.perf_counter() - started)
    median = statistics.median(samples)
    mad = statistics.median(abs(value - median) for value in samples)
    return median, mad, samples


class _TimedCodec:
    def __init__(self, codec: TransformerSnapshotCodec):
        self.base = codec
        self.identity = codec.identity
        self.callback_seconds = {"capture": 0.0}

    def reservation_bytes(self, state):
        return self.base.reservation_bytes(state)

    def capture(self, state):
        started = time.perf_counter()
        try:
            return self.base.capture(state)
        finally:
            self.callback_seconds["capture"] += time.perf_counter() - started

    def accounted_bytes(self, snapshot):
        return self.base.accounted_bytes(snapshot)

    def fork(self, snapshot):
        return self.base.fork(snapshot)

    def release(self, snapshot):
        return self.base.release(snapshot)

    def metadata(self, snapshot):
        return self.base.metadata(snapshot)


@torch.inference_mode()
def run_prefix_reuse_request(
    model,
    architecture: str,
    identity: CompatibilityIdentity,
    codec,
    cache: PrefixCache,
    token_ids: Tensor,
    *,
    adapter_branches=None,
    capture_result: bool = True,
) -> RequestOutcome:
    """Run one prompt via cold prefill, exact-hit logits, or partial KV reuse.

    This is benchmark orchestration around public model/cache/codec APIs, not a
    runtime/session integration. The cache entry and codec identity must agree.
    """
    if not isinstance(token_ids, Tensor):
        raise TypeError("token_ids must be a torch.Tensor")
    if token_ids.device.type != "cpu":
        raise ValueError("IE-026B.2 benchmark workflow is CPU-only")
    if token_ids.dtype != torch.long or token_ids.ndim != 2:
        raise ValueError("token_ids must be an int64 [1, sequence] tensor")
    if token_ids.size(0) != 1 or token_ids.size(1) < 1:
        raise ValueError("token_ids must contain one nonempty sequence")
    if codec.identity != identity:
        raise ValueError("codec identity must equal the PrefixCache key identity")

    started_total = time.perf_counter()
    capture_before = getattr(codec, "callback_seconds", {}).get("capture", 0.0)
    timings = {
        "lookup_seconds": 0.0,
        "fork_seconds": 0.0,
        "suffix_continuation_seconds": 0.0,
        "full_prefill_seconds": 0.0,
        "first_token_selection_seconds": 0.0,
        "cache_insertion_seconds": 0.0,
        "snapshot_capture_seconds": 0.0,
        "total_request_preparation_seconds": 0.0,
    }

    started = time.perf_counter()
    lease = cache.lookup(identity, token_ids[0].tolist())
    timings["lookup_seconds"] = time.perf_counter() - started
    insert_result = None

    if lease is None:
        started = time.perf_counter()
        logits, layers = model.forward_with_kv(token_ids, adapters=adapter_branches)
        timings["full_prefill_seconds"] = time.perf_counter() - started
        matched_tokens = 0
        processed_suffix_tokens = token_ids.size(1)
        mode = "miss"
        state = TransformerInferenceState.from_forward_result(
            identity, architecture, logits, layers
        )
    else:
        matched_tokens = lease.prefix_length
        try:
            started = time.perf_counter()
            restored = lease.fork()
            timings["fork_seconds"] = time.perf_counter() - started
        finally:
            lease.close()
        processed_suffix_tokens = token_ids.size(1) - matched_tokens
        if processed_suffix_tokens == 0:
            logits = restored.final_position_logits
            state = restored
            mode = "exact"
        else:
            suffix = token_ids[:, matched_tokens:]
            started = time.perf_counter()
            logits, layers = model.forward_with_kv(
                suffix, restored.layers, adapters=adapter_branches
            )
            timings["suffix_continuation_seconds"] = time.perf_counter() - started
            state = TransformerInferenceState.from_forward_result(
                identity, architecture, logits, layers
            )
            mode = "partial"

    started = time.perf_counter()
    first_token = int(logits[:, -1:, :].argmax(dim=-1).item())
    timings["first_token_selection_seconds"] = time.perf_counter() - started
    if capture_result and mode != "exact":
        started = time.perf_counter()
        insert_result = cache.insert(identity, token_ids[0].tolist(), state, codec)
        timings["cache_insertion_seconds"] = time.perf_counter() - started

    timings["snapshot_capture_seconds"] = (
        getattr(codec, "callback_seconds", {}).get("capture", 0.0) - capture_before
    )
    timings["total_request_preparation_seconds"] = time.perf_counter() - started_total
    forked_bytes = _storage_usage(restored) if lease is not None else MemoryUsage()
    return RequestOutcome(
        mode=mode,
        matched_tokens=matched_tokens,
        processed_suffix_tokens=processed_suffix_tokens,
        logits=logits,
        state=state,
        first_token_id=first_token,
        insert_result=insert_result,
        timings_seconds=timings,
        consumer_fork_bytes=forked_bytes,
        cache_owned_bytes=cache.statistics().accounted_bytes,
    )


def synthetic_token_ids(vocab_size: int, length: int, label: str) -> Tensor:
    """Stable pseudo-token IDs. These do not represent actual agent traffic."""
    if type(vocab_size) is not int or vocab_size < 2:
        raise ValueError("vocab_size must be an integer >= 2")
    if type(length) is not int or length < 0:
        raise ValueError("length must be a nonnegative integer")
    values: list[int] = []
    block = 0
    while len(values) < length:
        digest = hashlib.sha256(f"IE-026B.2\0{label}\0{block}".encode()).digest()
        for offset in range(0, len(digest), 4):
            values.append(
                int.from_bytes(digest[offset : offset + 4], "big") % vocab_size
            )
            if len(values) == length:
                break
        block += 1
    return torch.tensor([values], dtype=torch.long)


def coding_agent_prefix(
    vocab_size: int, length: int, *, project: str = "repo-A"
) -> Tensor:
    """Build deterministic segments labelled as shared coding-agent context."""
    segments = (
        ("shared-system-instructions", 32),
        ("shared-tool-definitions", 128),
        ("repository-instructions", 512),
        (f"project-context-{project}", 4096),
    )
    values: list[int] = []
    for label, segment_length in segments:
        if len(values) >= length:
            break
        take = min(segment_length, length - len(values))
        values.extend(synthetic_token_ids(vocab_size, take, label)[0].tolist())
    if len(values) < length:
        values.extend(
            synthetic_token_ids(
                vocab_size, length - len(values), f"conversation-prefix-{project}"
            )[0].tolist()
        )
    return torch.tensor([values[:length]], dtype=torch.long)


def coding_agent_suffix(
    vocab_size: int,
    length: int,
    *,
    agent: str,
    turn: int,
    request: str,
) -> Tensor:
    return synthetic_token_ids(
        vocab_size, length, f"agent={agent}|turn={turn}|request={request}"
    )


def run_agent_workload(
    model,
    architecture: str,
    identity: CompatibilityIdentity,
    codec,
    cache: PrefixCache,
    *,
    prefix_length: int,
    suffix_length: int,
    agents: int = 3,
) -> dict[str, Any]:
    """Run shared-prefix, divergent agents, repetition, multi-turn and miss events."""
    vocab_size = model.config.vocab_size
    prefix = coding_agent_prefix(vocab_size, prefix_length)
    events = []

    def process(label: str, prompt: Tensor):
        outcome = run_prefix_reuse_request(
            model, architecture, identity, codec, cache, prompt
        )
        with torch.inference_mode():
            full_logits, full_layers = model.forward_with_kv(prompt)
        if outcome.mode == "exact":
            reference_logits = full_logits[:, -1:, :]
            offset = prompt.size(1) - 1
        elif outcome.mode == "partial":
            offset = outcome.matched_tokens
            reference_logits = full_logits[:, offset:, :]
        else:
            offset = 0
            reference_logits = full_logits
        logit_error = (outcome.logits - reference_logits).abs().max().item()
        kv_error = max(
            (actual - expected).abs().max().item()
            for actual_layer, expected_layer in zip(
                outcome.state.layers, full_layers, strict=True
            )
            for actual, expected in zip(actual_layer, expected_layer, strict=True)
        )
        events.append(
            {
                "event": label,
                "mode": outcome.mode,
                "reused_tokens": outcome.matched_tokens,
                "processed_suffix_tokens": outcome.processed_suffix_tokens,
                "max_logit_absolute_error": logit_error,
                "max_kv_absolute_error": kv_error,
                "greedy_token_match": outcome.first_token_id
                == int(full_logits[:, -1:, :].argmax(dim=-1).item()),
            }
        )
        return outcome

    seed = process("seed_shared_prefix", prefix)
    first_prompt = None
    for agent_index in range(agents):
        agent = f"agent-{agent_index + 1}"
        suffix = coding_agent_suffix(
            vocab_size,
            suffix_length,
            agent=agent,
            turn=1,
            request="tool-result-and-task",
        )
        prompt = torch.cat((prefix, suffix), dim=1)
        process(f"{agent}-turn-1", prompt)
        if agent_index == 0:
            first_prompt = prompt

    if first_prompt is None:
        raise ValueError("agents must be positive")
    repeated = process("agent-1-identical-repeat", first_prompt)
    turn2_suffix_length = min(4, model.config.max_seq_len - first_prompt.size(1))
    if turn2_suffix_length > 0:
        turn2_suffix = coding_agent_suffix(
            vocab_size,
            turn2_suffix_length,
            agent="agent-1",
            turn=2,
            request="follow-up-tool-result",
        )
        process(
            "agent-1-growing-turn-2",
            torch.cat((first_prompt, turn2_suffix), dim=1),
        )
    unrelated = coding_agent_prefix(vocab_size, prefix_length, project="unrelated")
    if torch.equal(unrelated[:, :1], prefix[:, :1]):
        unrelated[:, 0] = (unrelated[:, 0] + 1) % vocab_size
    unrelated_suffix = coding_agent_suffix(
        vocab_size,
        suffix_length,
        agent="external-agent",
        turn=1,
        request="unrelated-project",
    )
    process("unrelated-no-prefix", torch.cat((unrelated, unrelated_suffix), dim=1))

    stats = cache.statistics()
    total_requests = stats.hits + stats.misses
    return {
        "events": events,
        "request_count": total_requests,
        "hit_rate": stats.hits / total_requests if total_requests else 0.0,
        "hits": stats.hits,
        "misses": stats.misses,
        "exact_prefix_hits": stats.exact_prefix_hits,
        "partial_prefix_hits": stats.partial_prefix_hits,
        "reused_tokens": stats.reused_tokens,
        "cache_owned_cpu_bytes": stats.accounted_bytes.cpu_bytes,
        "cache_owned_gpu_bytes": stats.accounted_bytes.gpu_bytes,
        "all_greedy_tokens_match": all(event["greedy_token_match"] for event in events),
        "max_logit_absolute_error": max(
            (event["max_logit_absolute_error"] for event in events), default=0.0
        ),
        "max_kv_absolute_error": max(
            (event["max_kv_absolute_error"] for event in events), default=0.0
        ),
        "seed_mode": seed.mode,
        "repeat_mode": repeated.mode,
    }


def _state_layout_identity(
    model: LoadedModel, namespace: str
) -> tuple[CompatibilityIdentity, TransformerSnapshotCodec]:
    config = model.config
    if model.architecture == FOUNDATION_ARCHITECTURE:
        heads = kv_heads = config.heads
        head_dim = config.width // config.heads
        layers = config.layers
        weight = model.model.embedding.weight
        positional = "foundation-rope-10000-v1"
    else:
        heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        layers = config.layers
        weight = model.model.embed_tokens.weight
        positional = f"bitnet-rope-theta-{config.rope_theta}-v1"
    layout = TransformerSnapshotCodec.layout_id(
        model.architecture,
        layers,
        heads,
        kv_heads,
        head_dim,
        config.vocab_size,
        config.max_seq_len,
        weight.dtype,
    )
    identity = CompatibilityIdentity(
        residency_id=f"ie026b2-{model.name}",
        model_revision=model.model_revision,
        adapter_identity=None,
        adapter_revision=None,
        execution_backend="reference",
        placement=str(weight.device),
        state_format=TRANSFORMER_STATE_FORMAT,
        state_layout=layout,
        positional_config=positional,
        security_namespace=namespace,
    )
    codec = TransformerSnapshotCodec(
        identity,
        architecture=model.architecture,
        layer_count=layers,
        query_heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=config.vocab_size,
        dtype=weight.dtype,
        device=weight.device,
        max_seq_len=config.max_seq_len,
    )
    return identity, codec


def _coding_tokens(vocab_size, prefix_length, suffix_length, *, consumer, suffix_label):
    prefix = coding_agent_prefix(vocab_size, prefix_length)
    suffix = coding_agent_suffix(
        vocab_size,
        suffix_length,
        agent=consumer,
        turn=1,
        request=suffix_label,
    )
    return torch.cat((prefix, suffix), dim=1), prefix


def _tensor_bytes_for_tensors(tensors: list[Tensor]) -> MemoryUsage:
    storages: dict[tuple[str, int | None, int], int] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (tensor.device.type, tensor.device.index, storage.data_ptr())
        storages[key] = storage.nbytes()
    cpu = sum(size for (kind, _index, _ptr), size in storages.items() if kind == "cpu")
    gpu = sum(size for (kind, _index, _ptr), size in storages.items() if kind == "cuda")
    return MemoryUsage(cpu, gpu)


@contextmanager
def _safe_timeout(seconds):
    """Best-effort per-sample wall timeout on the supported Linux workspace."""
    if seconds is None or not hasattr(signal, "setitimer"):
        yield
        return

    def alarm_handler(_signum, _frame):
        raise TimeoutError(f"benchmark sample exceeded {seconds} seconds")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


@contextmanager
def _timeout(seconds):
    with _safe_timeout(seconds):
        yield


def _model_descriptor(model: LoadedModel) -> dict[str, Any]:
    config = model.config
    weight = (
        model.model.embedding.weight
        if model.architecture == FOUNDATION_ARCHITECTURE
        else model.model.embed_tokens.weight
    )
    return {
        "name": model.name,
        "architecture": model.architecture,
        "model_revision": model.model_revision,
        "source": model.source,
        "dtype": str(weight.dtype),
        "device": str(weight.device),
        "vocab_size": config.vocab_size,
        "max_seq_len": config.max_seq_len,
        "layer_count": config.layers,
        "query_heads": config.heads
        if model.architecture == FOUNDATION_ARCHITECTURE
        else config.num_attention_heads,
        "kv_heads": config.heads
        if model.architecture == FOUNDATION_ARCHITECTURE
        else config.num_key_value_heads,
    }


def _median_and_mad(values: list[float]) -> tuple[float, float]:
    median = statistics.median(values)
    return median, statistics.median(abs(value - median) for value in values)


def _full_prefill_ms(
    model, prompt: Tensor, repeats: int, warmups: int
) -> tuple[float, float, list[float]]:
    def call():
        logits, _ = model.forward_with_kv(prompt)
        logits[:, -1:, :].argmax(dim=-1)

    return _measure_median(call, repeats, warmups)


def _benchmark_sample(
    model: LoadedModel,
    identity: CompatibilityIdentity,
    codec_base: TransformerSnapshotCodec,
    prefix_length: int,
    suffix_length: int,
    sample_index: int,
    args,
) -> dict[str, Any]:
    codec = TimedCodec(codec_base)
    cache = PrefixCache(MemoryBudget(args.cache_budget_mib * 1024 * 1024, gpu_bytes=0))
    prompt, prefix = _coding_tokens(
        model.vocab_size,
        prefix_length,
        suffix_length,
        consumer=f"agent-{sample_index % 3 + 1}",
        suffix_label=f"task-sample-{sample_index}",
    )
    with _timeout(args.case_timeout_seconds):
        population = run_prefix_reuse_request(
            model.model,
            model.architecture,
            identity,
            codec,
            cache,
            prefix,
        )
        prefix_prefill_samples = []
        with torch.inference_mode():
            for _ in range(args.timing_repeats):
                started = time.perf_counter()
                model.model.forward_with_kv(prefix)
                prefix_prefill_samples.append(time.perf_counter() - started)
        prefix_prefill_median, prefix_prefill_mad = _median_and_mad(
            prefix_prefill_samples
        )

        full_median, full_mad, full_samples = _full_prefill_ms(
            model.model, prompt, args.timing_repeats, args.warmups
        )
        with torch.inference_mode():
            logits, full_state_layers = model.model.forward_with_kv(prompt)
        reference_first_token = int(logits[:, -1:, :].argmax(dim=-1).item())

        reuse = run_prefix_reuse_request(
            model.model,
            model.architecture,
            identity,
            codec,
            cache,
            prompt,
        )
        if reuse.mode == "exact":
            compared_logits = reuse.logits
            reference_logits = logits[:, -1:, :]
        elif reuse.mode == "partial":
            compared_logits = reuse.logits
            reference_logits = logits[:, prefix_length:, :]
        else:
            compared_logits = reuse.logits
            reference_logits = logits
        torch.testing.assert_close(
            compared_logits,
            reference_logits,
            atol=1e-5 if model.architecture == FOUNDATION_ARCHITECTURE else 5e-2,
            rtol=1e-5 if model.architecture == FOUNDATION_ARCHITECTURE else 5e-2,
        )
        max_logit_error = (compared_logits - reference_logits).abs().max().item()
        max_kv_error = max(
            (actual - expected).abs().max().item()
            for actual_layer, expected_layer in zip(
                reuse.state.layers, full_state_layers, strict=True
            )
            for actual, expected in zip(actual_layer, expected_layer, strict=True)
        )
        torch.testing.assert_close(
            torch.tensor(reuse.first_token_id),
            torch.tensor(reference_first_token),
            atol=0,
            rtol=0,
        )

    prefix_size = codec_base.reservation_bytes(population.state)
    stats = cache.statistics()
    record = {
        "record_type": "sample",
        "model": model.name,
        "model_revision": model.model_revision,
        "architecture": model.architecture,
        "prefix_length": prefix_length,
        "suffix_length": suffix_length,
        "sample": sample_index,
        "synthetic_workload": True,
        "matched_tokens": reuse.matched_tokens,
        "processed_suffix_tokens": reuse.processed_suffix_tokens,
        "mode": reuse.mode,
        "first_token_agreement": reuse.first_token_id == reference_first_token,
        "max_logit_absolute_error": max_logit_error,
        "max_kv_absolute_error": max_kv_error,
        "prefix_snapshot_cpu_bytes": prefix_size.cpu_bytes,
        "prefix_snapshot_gpu_bytes": prefix_size.gpu_bytes,
        "consumer_fork_cpu_bytes": reuse.consumer_fork_bytes.cpu_bytes,
        "consumer_fork_gpu_bytes": reuse.consumer_fork_bytes.gpu_bytes,
        "cache_owned_cpu_bytes_after_request": stats.accounted_bytes.cpu_bytes,
        "cache_owned_gpu_bytes_after_request": stats.accounted_bytes.gpu_bytes,
        "prefix_prefill_ms": prefix_prefill_median * 1000,
        "prefix_prefill_mad_ms": prefix_prefill_mad * 1000,
        "cache_population_total_ms": population.timings_seconds[
            "total_request_preparation_seconds"
        ]
        * 1000,
        "snapshot_capture_ms": reuse.timings_seconds["snapshot_capture_seconds"] * 1000,
        "cache_insertion_ms": reuse.timings_seconds["cache_insertion_seconds"] * 1000,
        "lookup_ms": reuse.timings_seconds["lookup_seconds"] * 1000,
        "fork_ms": reuse.timings_seconds["fork_seconds"] * 1000,
        "suffix_continuation_ms": reuse.timings_seconds["suffix_continuation_seconds"]
        * 1000,
        "full_prefill_ms": full_median * 1000,
        "full_prefill_mad_ms": full_mad * 1000,
        "full_prefill_samples_ms": [value * 1000 for value in full_samples],
        "first_token_selection_ms": reuse.timings_seconds[
            "first_token_selection_seconds"
        ]
        * 1000,
        "request_preparation_ms": reuse.timings_seconds[
            "total_request_preparation_seconds"
        ]
        * 1000,
        "cache_exact_hits": stats.exact_prefix_hits,
        "cache_partial_hits": stats.partial_prefix_hits,
        "cache_misses": stats.misses,
        "cache_reused_tokens": stats.reused_tokens,
    }
    saving = record["full_prefill_ms"] - record["request_preparation_ms"]
    record["break_even_requests_including_population"] = (
        math.ceil(record["cache_population_total_ms"] / saving) if saving > 0 else None
    )
    cache.close()
    return record


def _workflow_record(
    model: LoadedModel,
    identity: CompatibilityIdentity,
    codec: TransformerSnapshotCodec,
    prefix_length: int,
    suffix_length: int,
    cache_budget_mib: int,
) -> dict[str, Any]:
    cache = PrefixCache(MemoryBudget(cache_budget_mib * 1024 * 1024, 0))
    outcome = run_agent_workload(
        model.model,
        model.architecture,
        identity,
        TimedCodec(codec),
        cache,
        prefix_length=prefix_length,
        suffix_length=suffix_length,
        agents=3,
    )
    cache.close()
    return {
        "record_type": "workflow",
        "model": model.name,
        "model_revision": model.model_revision,
        "architecture": model.architecture,
        "prefix_length": prefix_length,
        "suffix_length": suffix_length,
        "synthetic_workload": True,
        **outcome,
    }


def _lifecycle_record(
    model: LoadedModel,
    identity: CompatibilityIdentity,
    codec: TransformerSnapshotCodec,
    prefix_length: int,
) -> dict[str, Any]:
    vocab = model.vocab_size
    first = coding_agent_prefix(vocab, prefix_length, project="lifecycle-project-A")
    second = coding_agent_prefix(vocab, prefix_length, project="lifecycle-project-B")
    if torch.equal(first[:, :1], second[:, :1]):
        second[:, 0] = (second[:, 0] + 1) % vocab
    with torch.inference_mode():
        first_logits, first_cache = model.model.forward_with_kv(first)
        first_state = TransformerInferenceState.from_forward_result(
            identity, model.architecture, first_logits, first_cache
        )
    size = codec.reservation_bytes(first_state)
    cache = PrefixCache(MemoryBudget(size.cpu_bytes, size.gpu_bytes))
    first_insert = cache.insert(identity, first[0].tolist(), first_state, codec)
    lease = cache.lookup(identity, first[0].tolist())
    if lease is None:
        raise RuntimeError("seeded lifecycle entry was not found")

    second_outcome = run_prefix_reuse_request(
        model.model, model.architecture, identity, codec, cache, second
    )
    rejected_while_pinned = second_outcome.insert_result
    lease.close()
    after_release = cache.insert(
        identity, second[0].tolist(), second_outcome.state, codec
    )
    evicted_fallback = run_prefix_reuse_request(
        model.model, model.architecture, identity, codec, cache, first
    )
    invalidated_count = cache.invalidate_identity(identity)
    bytes_after_invalidation = cache.statistics().accounted_bytes.cpu_bytes
    invalidated_fallback = run_prefix_reuse_request(
        model.model, model.architecture, identity, codec, cache, second
    )
    record = {
        "record_type": "lifecycle",
        "model": model.name,
        "prefix_length": prefix_length,
        "first_insert": first_insert.value,
        "insert_while_leased": rejected_while_pinned.value
        if rejected_while_pinned
        else None,
        "insert_after_lease_release": after_release.value,
        "evicted_prefix_fallback": evicted_fallback.mode,
        "cache_owned_bytes_after_invalidation": bytes_after_invalidation,
        "invalidated_entries": invalidated_count,
        "invalidation_fallback": invalidated_fallback.mode,
    }
    cache.close()
    return record


def _available_case_plan(model: LoadedModel, args):
    default_prefixes = (
        [1, 3, 5]
        if model.name == "bitnet-small-synthetic-fixture"
        else list(DEFAULT_PREFIX_LENGTHS)
    )
    default_suffixes = (
        [0, 1, 2, 4]
        if model.name == "bitnet-small-synthetic-fixture"
        else list(DEFAULT_SUFFIX_LENGTHS)
    )
    prefixes = (
        args.prefix_lengths if args.prefix_lengths is not None else default_prefixes
    )
    suffixes = (
        args.suffix_lengths if args.suffix_lengths is not None else default_suffixes
    )
    return _select_cases(prefixes, suffixes, model.max_seq_len, args.max_cases)


def _checkpoint_info(model: LoadedModel) -> dict[str, Any]:
    path = Path(model.source)
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        return {"source": model.source, "size_bytes": None, "mtime_ns": None}
    stat = path.stat()
    return {
        "source": model.source,
        "weights_size_bytes": stat.st_size,
        "weights_mtime_ns": stat.st_mtime_ns,
        "model_revision": model.model_revision,
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _summarize(
    records: list[dict[str, Any]], manifest: dict[str, Any]
) -> dict[str, Any]:
    latest = {}
    for row in records:
        latest[row["record_id"]] = row
    complete = [row for row in latest.values() if row.get("status") == "complete"]
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in complete:
        if row.get("record_type") == "sample":
            key = (row["model"], row["prefix_length"], row["suffix_length"])
            groups.setdefault(key, []).append(row)
    summaries = []
    for (model, prefix, suffix), rows in sorted(groups.items()):
        full = [row["full_prefill_ms"] for row in rows]
        reuse = [row["request_preparation_ms"] for row in rows]
        seed = [row["cache_population_total_ms"] for row in rows]
        full_median, full_mad = _median_and_mad(full)
        reuse_median, reuse_mad = _median_and_mad(reuse)
        seed_median, _seed_mad = _median_and_mad(seed)
        saving = full_median - reuse_median
        summaries.append(
            {
                "model": model,
                "prefix_length": prefix,
                "suffix_length": suffix,
                "samples": len(rows),
                "median_full_prefill_ms": full_median,
                "mad_full_prefill_ms": full_mad,
                "median_reuse_preparation_ms": reuse_median,
                "mad_reuse_preparation_ms": reuse_mad,
                "median_cache_population_ms": seed_median,
                "median_saving_per_request_ms": saving,
                "break_even_reuses": math.ceil(seed_median / saving)
                if saving > 0
                else None,
                "median_cache_owned_bytes_cpu": statistics.median(
                    row["cache_owned_cpu_bytes_after_request"] for row in rows
                ),
                "median_consumer_fork_bytes_cpu": statistics.median(
                    row["consumer_fork_cpu_bytes"] for row in rows
                ),
                "greedy_token_agreement": sum(
                    bool(row["first_token_agreement"]) for row in rows
                )
                / len(rows),
                "max_logit_absolute_error": max(
                    row["max_logit_absolute_error"] for row in rows
                ),
                "max_kv_absolute_error": max(
                    row["max_kv_absolute_error"] for row in rows
                ),
                "median_reused_tokens": statistics.median(
                    row["matched_tokens"] for row in rows
                ),
            }
        )
    return {
        "manifest": manifest,
        "record_count": len(latest),
        "completed_records": len(complete),
        "incomplete_records": len(latest) - len(complete),
        "sample_summaries": summaries,
        "workflow_records": [
            row for row in complete if row.get("record_type") != "sample"
        ],
    }


def _write_text_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "IE-026B.2 end-to-end prefix reuse CPU qualification",
        f"Run ID: {summary['manifest']['run_id']}",
        "Synthetic request histories are deterministic pseudo-token IDs, not real coding-agent traffic.",
        "",
        "model | P | S | samples | full ms | reuse ms | break-even | cache CPU B | fork CPU B | greedy | max logit err | max KV err",
    ]
    for row in summary["sample_summaries"]:
        lines.append(
            " | ".join(
                str(value)
                for value in (
                    row["model"],
                    row["prefix_length"],
                    row["suffix_length"],
                    row["samples"],
                    f"{row['median_full_prefill_ms']:.4f}",
                    f"{row['median_reuse_preparation_ms']:.4f}",
                    row["break_even_reuses"],
                    row["median_cache_owned_bytes_cpu"],
                    row["median_consumer_fork_bytes_cpu"],
                    f"{row['greedy_token_agreement']:.3f}",
                    f"{row['max_logit_absolute_error']:.6g}",
                    f"{row['max_kv_absolute_error']:.6g}",
                )
            )
        )
    lines.extend(
        [
            "",
            "Workflow records:",
            json.dumps(summary["workflow_records"], indent=2, sort_keys=True),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _model_request_defaults(model: LoadedModel, args):
    prefixes = args.prefix_lengths
    suffixes = args.suffix_lengths
    if prefixes is None:
        prefixes = (
            [1, 3, 5]
            if model.name == "bitnet-small-synthetic-fixture"
            else list(DEFAULT_PREFIX_LENGTHS)
        )
    if suffixes is None:
        suffixes = (
            [0, 1, 2, 4]
            if model.name == "bitnet-small-synthetic-fixture"
            else list(DEFAULT_SUFFIX_LENGTHS)
        )
    return prefixes, suffixes


def _run_model(
    model: LoadedModel,
    args,
    run_dir: Path,
    rows: list[dict[str, Any]],
    run_started: float,
) -> None:
    prefixes, suffixes = _model_request_defaults(model, args)
    cases, skipped = _select_cases(
        prefixes, suffixes, model.max_seq_len, args.max_cases
    )
    identity, base_codec = _state_layout_identity(
        model, namespace="ie026b2-synthetic-agent-workload"
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest.setdefault("models", {})[model.name] = {
        **_model_descriptor(model),
        "checkpoint": _checkpoint_info(model),
        "case_plan": cases,
        "context_skipped_cases": skipped,
    }
    _atomic_json(run_dir / "manifest.json", manifest)
    completed = {row["record_id"] for row in rows if row.get("status") == "complete"}
    cache_budget_bytes = args.cache_budget_mib * 1024 * 1024

    for prefix_length, suffix_length in cases:
        case_id = f"{model.name}-p{prefix_length}-s{suffix_length}"
        for sample in range(args.samples):
            record_id = f"sample:{case_id}:{sample}"
            if record_id in completed:
                continue
            try:
                with _timeout(args.case_timeout_seconds):
                    codec = TimedCodec(base_codec)
                    cache = PrefixCache(MemoryBudget(cache_budget_bytes, 0))
                    prefix = coding_agent_prefix(model.vocab_size, prefix_length)
                    seed_outcome = run_prefix_reuse_request(
                        model.model,
                        model.architecture,
                        identity,
                        codec,
                        cache,
                        prefix,
                    )
                    if seed_outcome.mode != "miss":
                        raise RuntimeError("new per-sample cache did not start cold")

                    prompt, _ = _coding_tokens(
                        model.vocab_size,
                        prefix_length,
                        suffix_length,
                        consumer=f"agent-{sample % 3 + 1}",
                        suffix_label=f"request-{sample}",
                    )

                    def full_prefill(current_prompt=prompt):
                        logits, _state = model.model.forward_with_kv(current_prompt)
                        logits[:, -1:, :].argmax(dim=-1)

                    full_ms, full_mad, raw_full = _measure_median(
                        full_prefill, args.timing_repeats, args.warmups
                    )
                    outcome = run_prefix_reuse_request(
                        model.model,
                        model.architecture,
                        identity,
                        codec,
                        cache,
                        prompt,
                    )
                    full_logits, full_layers = model.model.forward_with_kv(prompt)
                    if outcome.mode == "exact":
                        expected_logits = full_logits[:, -1:, :]
                    elif outcome.mode == "partial":
                        expected_logits = full_logits[:, prefix_length:, :]
                    else:
                        expected_logits = full_logits
                    tolerance = (
                        (1e-5, 1e-5)
                        if model.architecture == FOUNDATION_ARCHITECTURE
                        else (5e-2, 5e-2)
                    )
                    torch.testing.assert_close(
                        outcome.logits,
                        expected_logits,
                        atol=tolerance[0],
                        rtol=tolerance[1],
                    )
                    max_logit_error = (
                        (outcome.logits - expected_logits).abs().max().item()
                    )
                    max_kv_error = max(
                        (actual - expected).abs().max().item()
                        for actual_layer, expected_layer in zip(
                            outcome.state.layers, full_layers, strict=True
                        )
                        for actual, expected in zip(
                            actual_layer, expected_layer, strict=True
                        )
                    )
                    expected_token = int(full_logits[:, -1:, :].argmax(dim=-1).item())
                    stats = cache.statistics()
                    row = {
                        "record_id": record_id,
                        "record_type": "sample",
                        "status": "complete",
                        "model": model.name,
                        "model_revision": model.model_revision,
                        "architecture": model.architecture,
                        "synthetic_workload": True,
                        "prefix_length": prefix_length,
                        "suffix_length": suffix_length,
                        "sample": sample,
                        "mode": outcome.mode,
                        "matched_tokens": outcome.matched_tokens,
                        "processed_suffix_tokens": outcome.processed_suffix_tokens,
                        "prefix_population_total_ms": seed_outcome.timings_seconds[
                            "total_request_preparation_seconds"
                        ]
                        * 1000,
                        "prefix_prefill_ms": seed_outcome.timings_seconds[
                            "full_prefill_seconds"
                        ]
                        * 1000,
                        "prefix_capture_ms": seed_outcome.timings_seconds[
                            "snapshot_capture_seconds"
                        ]
                        * 1000,
                        "full_prefill_ms": full_ms * 1000,
                        "full_prefill_mad_ms": full_mad * 1000,
                        "full_prefill_samples_ms": [value * 1000 for value in raw_full],
                        "snapshot_capture_ms": outcome.timings_seconds[
                            "snapshot_capture_seconds"
                        ]
                        * 1000,
                        "cache_insertion_ms": outcome.timings_seconds[
                            "cache_insertion_seconds"
                        ]
                        * 1000,
                        "lookup_ms": outcome.timings_seconds["lookup_seconds"] * 1000,
                        "fork_ms": outcome.timings_seconds["fork_seconds"] * 1000,
                        "suffix_continuation_ms": outcome.timings_seconds[
                            "suffix_continuation_seconds"
                        ]
                        * 1000,
                        "first_token_selection_ms": outcome.timings_seconds[
                            "first_token_selection_seconds"
                        ]
                        * 1000,
                        "request_preparation_ms": outcome.timings_seconds[
                            "total_request_preparation_seconds"
                        ]
                        * 1000,
                        "cache_owned_bytes_cpu": stats.accounted_bytes.cpu_bytes,
                        "cache_owned_bytes_gpu": stats.accounted_bytes.gpu_bytes,
                        "consumer_fork_bytes_cpu": outcome.consumer_fork_bytes.cpu_bytes,
                        "consumer_fork_bytes_gpu": outcome.consumer_fork_bytes.gpu_bytes,
                        "cache_exact_hits": stats.exact_prefix_hits,
                        "cache_partial_hits": stats.partial_prefix_hits,
                        "cache_misses": stats.misses,
                        "reused_token_count": stats.reused_tokens,
                        "first_token_agreement": outcome.first_token_id
                        == expected_token,
                        "max_logit_absolute_error": max_logit_error,
                        "max_kv_absolute_error": max_kv_error,
                    }
                    saving = row["full_prefill_ms"] - row["request_preparation_ms"]
                    row["break_even_requests_including_population"] = (
                        math.ceil(row["prefix_population_total_ms"] / saving)
                        if saving > 0
                        else None
                    )
                    _append_jsonl(run_dir / "results.jsonl", row)
                    rows.append(row)
                    completed.add(record_id)
                    cache.close()
            except TimeoutError as error:
                row = {
                    "record_id": record_id,
                    "record_type": "sample",
                    "status": "timeout",
                    "model": model.name,
                    "prefix_length": prefix_length,
                    "suffix_length": suffix_length,
                    "sample": sample,
                    "error": str(error),
                }
                _append_jsonl(run_dir / "results.jsonl", row)
                rows.append(row)
            except Exception as error:  # noqa: BLE001 - record per-case benchmark failures and continue.
                row = {
                    "record_id": record_id,
                    "record_type": "sample",
                    "status": "failed",
                    "model": model.name,
                    "prefix_length": prefix_length,
                    "suffix_length": suffix_length,
                    "sample": sample,
                    "error": f"{type(error).__name__}: {error}",
                }
                _append_jsonl(run_dir / "results.jsonl", row)
                rows.append(row)

    if (
        args.total_timeout_seconds
        and time.monotonic() - run_started >= args.total_timeout_seconds
    ):
        return
    workload_prefixes = [prefix for prefix, _suffix in cases]
    if workload_prefixes:
        workflow_prefix = min(workload_prefixes)
        workflow_suffix = min(4, model.max_seq_len - workflow_prefix)
        workflow_id = f"workflow:{model.name}:p{workflow_prefix}:s{workflow_suffix}"
        if workflow_id not in completed:
            try:
                with _timeout(args.case_timeout_seconds):
                    workflow = run_agent_workload(
                        model.model,
                        model.architecture,
                        identity,
                        TimedCodec(base_codec),
                        PrefixCache(MemoryBudget(cache_budget_bytes, 0)),
                        prefix_length=workflow_prefix,
                        suffix_length=workflow_suffix,
                        agents=args.agent_consumers,
                    )
                row = {
                    "record_id": workflow_id,
                    "status": "complete",
                    **workflow,
                    "model": model.name,
                    "prefix_length": workflow_prefix,
                    "suffix_length": workflow_suffix,
                }
            except Exception as error:  # noqa: BLE001 - record per-case benchmark failures and continue.
                row = {
                    "record_id": workflow_id,
                    "record_type": "workflow",
                    "status": "failed",
                    "model": model.name,
                    "error": f"{type(error).__name__}: {error}",
                }
            _append_jsonl(run_dir / "results.jsonl", row)
            rows.append(row)

    if (
        args.total_timeout_seconds
        and time.monotonic() - run_started >= args.total_timeout_seconds
    ):
        return
    lifecycle_prefix = min(workflow_prefix if workload_prefixes else 1, 32)
    lifecycle_id = f"lifecycle:{model.name}:p{lifecycle_prefix}"
    if lifecycle_id not in completed:
        try:
            with _timeout(args.case_timeout_seconds):
                row = _lifecycle_record(
                    model,
                    identity,
                    base_codec,
                    lifecycle_prefix,
                )
                row.update(
                    {
                        "record_id": lifecycle_id,
                        "status": "complete",
                    }
                )
        except Exception as error:  # noqa: BLE001 - record per-case benchmark failures and continue.
            row = {
                "record_id": lifecycle_id,
                "record_type": "lifecycle",
                "status": "failed",
                "model": model.name,
                "error": f"{type(error).__name__}: {error}",
            }
        _append_jsonl(run_dir / "results.jsonl", row)
        rows.append(row)


def _manifest_config(args) -> dict[str, Any]:
    models = []
    for name in args.models:
        if name == "foundation":
            checkpoint = args.foundation_checkpoint
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Foundation checkpoint not found: {checkpoint}"
                )
            stat = checkpoint.stat()
            models.append(
                {
                    "name": name,
                    "source": str(checkpoint.resolve()),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "revision": "foundation-control-5901-local-reference",
                }
            )
        elif name == "bitnet-fixture":
            models.append(
                {"name": name, "revision": "bitnet-ie026b2-deterministic-fixture-r1"}
            )
        else:
            checkpoint = args.bitnet_checkpoint or discover_local_bitnet_checkpoint()
            if checkpoint is None:
                raise FileNotFoundError(
                    "Pinned BitNet cache is unavailable; checked "
                    f"{DEFAULT_BITNET_DIRECTORY}. No download is attempted."
                )
            weights = (
                checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
            )
            stat = weights.stat()
            models.append(
                {
                    "name": name,
                    "source": str(checkpoint.resolve()),
                    "weights_size_bytes": stat.st_size,
                    "weights_mtime_ns": stat.st_mtime_ns,
                    "revision": BITNET_REVISION,
                }
            )
    return {
        "models": models,
        "prefix_lengths": args.prefix_lengths,
        "suffix_lengths": args.suffix_lengths,
        "samples": args.samples,
        "warmups": args.warmups,
        "timing_repeats": args.timing_repeats,
        "max_cases": args.max_cases,
        "cache_budget_mib": args.cache_budget_mib,
        "threads": args.threads,
        "case_timeout_seconds": args.case_timeout_seconds,
        "agent_consumers": args.agent_consumers,
        "cpu_only": True,
        "synthetic_histories": True,
    }


def _write_manifest(
    run_dir: Path, configuration: dict[str, Any], *, resume: bool
) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if path.exists():
        if not resume:
            raise FileExistsError(f"Report run already exists: {run_dir}; use --resume")
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("configuration") != configuration:
            raise ValueError(
                "Cannot resume because benchmark configuration or local checkpoints changed"
            )
        return existing
    if resume:
        raise FileNotFoundError(f"No manifest to resume under {run_dir}")
    manifest = {
        "run_id": run_dir.name,
        "created_utc": datetime.now(UTC).isoformat(),
        "configuration": configuration,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
        },
        "synthetic_workload_note": "Hash-seeded pseudo token IDs encode shared and divergent context labels; they are not real coding-agent traffic.",
    }
    _atomic_json(path, manifest)
    return manifest


def _summary(
    run_dir: Path, manifest: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    completed = [row for row in rows if row.get("status") == "complete"]
    samples_by_key: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in completed:
        if row.get("record_type") == "sample":
            key = (row["model"], row["prefix_length"], row["suffix_length"])
            samples_by_key.setdefault(key, []).append(row)
    summaries = []
    for (model, prefix, suffix), samples in sorted(samples_by_key.items()):
        full = [sample["full_prefill_ms"] for sample in samples]
        reuse = [sample["request_preparation_ms"] for sample in samples]
        full_median, full_mad = _median_and_mad(full)
        reuse_median, reuse_mad = _median_and_mad(reuse)
        population_median, _population_mad = _median_and_mad(
            [sample["cache_population_total_ms"] for sample in samples]
        )
        saving = full_median - reuse_median
        summaries.append(
            {
                "model": model,
                "prefix_length": prefix,
                "suffix_length": suffix,
                "samples": len(samples),
                "median_full_prefill_ms": full_median,
                "mad_full_prefill_ms": full_mad,
                "median_request_preparation_ms": reuse_median,
                "mad_request_preparation_ms": reuse_mad,
                "median_population_cost_ms": population_median,
                "median_saving_per_reuse_ms": saving,
                "break_even_reuses_including_population": math.ceil(
                    population_median / saving
                )
                if saving > 0
                else None,
                "hit_rate": sum(sample["mode"] != "miss" for sample in samples)
                / len(samples),
                "median_reused_tokens": statistics.median(
                    sample["matched_tokens"] for sample in samples
                ),
                "max_logit_absolute_error": max(
                    sample["max_logit_absolute_error"] for sample in samples
                ),
                "max_kv_absolute_error": max(
                    sample["max_kv_absolute_error"] for sample in samples
                ),
                "greedy_token_agreement": sum(
                    sample["first_token_agreement"] for sample in samples
                )
                / len(samples),
                "median_cache_owned_cpu_bytes": statistics.median(
                    sample["cache_owned_cpu_bytes_after_request"] for sample in samples
                ),
                "median_consumer_fork_cpu_bytes": statistics.median(
                    sample["consumer_fork_cpu_bytes"] for sample in samples
                ),
            }
        )
    return {
        "manifest": manifest,
        "records": len(rows),
        "completed_records": len(completed),
        "incomplete_records": len(rows) - len(completed),
        "case_summaries": summaries,
        "workflows": [row for row in completed if row.get("record_type") != "sample"],
    }


def _write_summary_text(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "IE-026B.2 CPU prefix reuse qualification",
        f"Run: {summary['manifest']['run_id']}",
        "Synthetic token histories represent prompt structure, not measured real agent traffic.",
        "",
        "model | prefix | suffix | n | full ms (median/MAD) | reuse ms (median/MAD) | break-even | hit | reused tokens | cache CPU B | fork CPU B | max logit err | max KV err",
    ]
    for row in summary["case_summaries"]:
        values = (
            row["model"],
            row["prefix_length"],
            row["suffix_length"],
            row["samples"],
            f"{row['median_full_prefill_ms']:.4f}/{row['mad_full_prefill_ms']:.4f}",
            f"{row['median_request_preparation_ms']:.4f}/{row['mad_request_preparation_ms']:.4f}",
            row["break_even_reuses_including_population"],
            f"{row['hit_rate']:.3f}",
            row["median_reused_tokens"],
            row["median_cache_owned_cpu_bytes"],
            row["median_consumer_fork_cpu_bytes"],
            f"{row['max_logit_absolute_error']:.6g}",
            f"{row['max_kv_absolute_error']:.6g}",
        )
        lines.append(" | ".join(map(str, values)))
    lines.extend(
        [
            "",
            "Workflows:",
            json.dumps(summary["workflows"], indent=2, sort_keys=True),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(args) -> Path:
    if not args.models:
        raise ValueError("Select at least one model")
    if args.samples < 1 or args.warmups < 0 or args.timing_repeats < 1:
        raise ValueError("samples/repeats must be positive and warmups nonnegative")
    if args.max_cases < 1 or args.cache_budget_mib < 1 or args.threads < 1:
        raise ValueError("case limit, cache budget, and thread count must be positive")

    configuration = _manifest_config(args)
    run_id = args.run_id or datetime.now(UTC).strftime("run-%Y%m%dT%H%M%S.%fZ")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError(
            "run_id may contain only letters, numbers, dot, underscore, and hyphen"
        )
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = _write_manifest(run_dir, configuration, resume=args.resume)
    results_path = run_dir / "results.jsonl"
    rows = _load_jsonl(results_path)
    rows_by_id = {row.get("record_id"): row for row in rows}

    prior_threads = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    start_total = time.monotonic()
    try:
        with _timeout(args.model_load_timeout_seconds):
            models = _load_models(args)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest["loaded_models"] = [_model_descriptor(model) for model in models]
        _atomic_json(run_dir / "manifest.json", manifest)

        for model in models:
            prefixes, suffixes = _model_request_defaults(model, args)
            cases, skipped = _select_cases(
                prefixes, suffixes, model.max_seq_len, args.max_cases
            )
            identity, codec = _state_layout_identity(
                model, namespace="ie026b2-synthetic-agent-workload"
            )
            for prefix, suffix in cases:
                case_id = f"sample:{model.name}:p{prefix}:s{suffix}"
                for sample in range(args.samples):
                    record_id = f"{case_id}:sample-{sample}"
                    if rows_by_id.get(record_id, {}).get("status") == "complete":
                        continue
                    elapsed = time.monotonic() - start_total
                    if (
                        args.total_timeout_seconds
                        and elapsed >= args.total_timeout_seconds
                    ):
                        break
                    try:
                        with _timeout(args.case_timeout_seconds):
                            record = _benchmark_sample(
                                model,
                                identity,
                                codec,
                                prefix,
                                suffix,
                                sample,
                                args,
                            )
                        record.update(
                            {
                                "record_id": record_id,
                                "status": "complete",
                                "context_skipped_cases": skipped,
                            }
                        )
                    except TimeoutError as error:
                        record = {
                            "record_id": record_id,
                            "record_type": "sample",
                            "status": "timeout",
                            "model": model.name,
                            "prefix_length": prefix,
                            "suffix_length": suffix,
                            "sample": sample,
                            "error": str(error),
                        }
                    except Exception as error:  # noqa: BLE001 - record per-case benchmark failures and continue.
                        record = {
                            "record_id": record_id,
                            "record_type": "sample",
                            "status": "failed",
                            "model": model.name,
                            "prefix_length": prefix,
                            "suffix_length": suffix,
                            "sample": sample,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    _append_jsonl(results_path, record)
                    rows_by_id[record_id] = record
                if (
                    args.total_timeout_seconds
                    and time.monotonic() - start_total >= args.total_timeout_seconds
                ):
                    break

            if (
                args.total_timeout_seconds
                and time.monotonic() - start_total >= args.total_timeout_seconds
            ):
                break

            workflow_prefix = min((prefix for prefix, _suffix in cases), default=None)
            if workflow_prefix is not None:
                workflow_suffix = min(
                    4, max(0, model.max_seq_len - workflow_prefix - 1)
                )
                workflow_id = (
                    f"workflow:{model.name}:p{workflow_prefix}:s{workflow_suffix}"
                )
                if rows_by_id.get(workflow_id, {}).get("status") != "complete":
                    try:
                        with _timeout(args.case_timeout_seconds):
                            workflow = run_agent_workload(
                                model.model,
                                model.architecture,
                                identity,
                                TimedCodec(codec),
                                PrefixCache(
                                    MemoryBudget(args.cache_budget_mib * 1024 * 1024, 0)
                                ),
                                prefix_length=workflow_prefix,
                                suffix_length=workflow_suffix,
                                agents=args.agent_consumers,
                            )
                        record = {
                            "record_id": workflow_id,
                            "record_type": "workflow",
                            "status": "complete",
                            "model": model.name,
                            "prefix_length": workflow_prefix,
                            "suffix_length": workflow_suffix,
                            **workflow,
                        }
                    except Exception as error:  # noqa: BLE001 - record per-case benchmark failures and continue.
                        record = {
                            "record_id": workflow_id,
                            "record_type": "workflow",
                            "status": "failed",
                            "model": model.name,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    _append_jsonl(results_path, record)
                    rows_by_id[workflow_id] = record

            if (
                args.total_timeout_seconds
                and time.monotonic() - start_total >= args.total_timeout_seconds
            ):
                break
            lifecycle_prefix = min(workflow_prefix or 1, 32)
            lifecycle_id = f"lifecycle:{model.name}:p{lifecycle_prefix}"
            if rows_by_id.get(lifecycle_id, {}).get("status") != "complete":
                try:
                    with _timeout(args.case_timeout_seconds):
                        record = _lifecycle_record(
                            model, identity, codec, lifecycle_prefix
                        )
                    record.update(
                        {
                            "record_id": lifecycle_id,
                            "record_type": "lifecycle",
                            "status": "complete",
                        }
                    )
                except Exception as error:  # noqa: BLE001 - record per-case benchmark failures and continue.
                    record = {
                        "record_id": lifecycle_id,
                        "record_type": "lifecycle",
                        "status": "failed",
                        "model": model.name,
                        "error": f"{type(error).__name__}: {error}",
                    }
                _append_jsonl(results_path, record)
                rows_by_id[lifecycle_id] = record
            if (
                args.total_timeout_seconds
                and time.monotonic() - start_total >= args.total_timeout_seconds
            ):
                break

        current_rows = list(rows_by_id.values())
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        summary = _summary(run_dir, manifest, current_rows)
        _atomic_json(run_dir / "summary.json", summary)
        _write_summary_text(run_dir / "summary.txt", summary)
        return run_dir
    finally:
        torch.set_num_threads(prior_threads)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("foundation", "bitnet", "bitnet-fixture"),
        default=["foundation", "bitnet-fixture"],
        help="bitnet loads only the already-cached official checkpoint; no downloads occur",
    )
    parser.add_argument(
        "--foundation-checkpoint", type=Path, default=DEFAULT_FOUNDATION_CHECKPOINT
    )
    parser.add_argument("--bitnet-checkpoint", type=Path)
    parser.add_argument("--prefix-lengths", nargs="+", type=int)
    parser.add_argument("--suffix-lengths", nargs="+", type=int)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--max-cases", type=int, default=8)
    parser.add_argument("--agent-consumers", type=int, default=3)
    parser.add_argument("--cache-budget-mib", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model-load-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--case-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--total-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--show-checkpoints", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.samples < 1 or args.warmups < 0 or args.timing_repeats < 1:
        parser.error("samples and timing repeats must be positive; warmups nonnegative")
    if args.max_cases < 1 or args.agent_consumers < 1 or args.cache_budget_mib < 1:
        parser.error("max cases, agent consumers, and cache budget must be positive")
    if (
        args.threads < 1
        or args.model_load_timeout_seconds <= 0
        or args.case_timeout_seconds <= 0
        or args.total_timeout_seconds <= 0
    ):
        parser.error("thread count and timeout values must be positive")
    if args.show_checkpoints:
        print(f"Foundation: {args.foundation_checkpoint}")
        print(f"Official BitNet cache: {discover_local_bitnet_checkpoint()}")
        return 0
    if "bitnet" in args.models:
        checkpoint = args.bitnet_checkpoint or discover_local_bitnet_checkpoint()
        if checkpoint is None:
            parser.error(
                "Official BitNet checkpoint is unavailable locally. Checked "
                f"{DEFAULT_BITNET_DIRECTORY}. No download is attempted."
            )
        print(
            "Real BitNet CPU qualification will load the pinned local 2B checkpoint; "
            "use --case-timeout-seconds and --total-timeout-seconds to bound it.",
            file=sys.stderr,
        )
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id of an existing report run")
    if not args.resume and args.run_id is None:
        args.run_id = datetime.now(UTC).strftime("run-%Y%m%dT%H%M%S.%fZ")
    try:
        run_dir = run_benchmark(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"IE-026B.2 reports: {run_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
