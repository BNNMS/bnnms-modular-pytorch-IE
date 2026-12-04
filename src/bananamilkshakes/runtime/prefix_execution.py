"""Standalone Transformer prefix reuse execution primitive.

This module provides a production-quality, architecture-independent prefix reuse
execution component that operates through the existing PrefixCache and
TransformerSnapshotCodec interfaces without requiring InferenceSession or
scheduler integration.

The component supports cold miss, exact hit, and partial hit execution paths
with deterministic behavior, explicit compatibility identities, and optional
cache insertion policy control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from .prefix_cache import (
    CompatibilityIdentity,
    InsertResult,
    MemoryBudget,
    PrefixCache,
    PrefixLease,
    SnapshotCodec,
)
from .transformer_snapshot import (
    BITNET_ARCHITECTURE,
    FOUNDATION_ARCHITECTURE,
    TransformerInferenceState,
)


@dataclass
class PrefixExecutionOutcome:
    """Consumer-owned model state and metadata for a completed prefix request."""

    mode: str  # "cold_miss", "exact_hit", "partial_hit"
    state: TransformerInferenceState
    matched_tokens: int = 0
    new_tokens: int = 0
    first_token_id: int | None = None
    logits_shape: tuple[int, ...] = field(default_factory=tuple)
    kv_layers_count: int = 0
    insert_result: InsertResult | None = None
    insert_rejected_reason: str | None = None

    @property
    def final_position_logits(self) -> Tensor:
        return self.state.final_position_logits

    @property
    def logits(self) -> Tensor:
        return self.state.final_position_logits

    @property
    def new_kv_cache(self) -> tuple[tuple[Tensor, Tensor], ...]:
        return self.state.layers


class PrefixExecutionError(ValueError):
    """Prefix execution error for validation and boundary violations."""


class PrefixExecutionCancelled(Exception):
    """Raised when execution is explicitly cancelled by caller."""


def prepare_prefix_execution(
    model: Any,
    architecture: str,
    tokens: Tensor,
    identity: CompatibilityIdentity,
    cache: PrefixCache,
    codec: SnapshotCodec | None = None,
    max_seq_len: int | None = None,
    insert_enabled: bool = True,
    insert_budget: MemoryBudget | None = None,
    adapters: dict[str, Any] | None = None,
) -> PrefixExecutionOutcome:
    """Execute prefix reuse with cold miss, exact hit, or partial hit paths.

    Args:
        model: Foundation or BitNet model instance with forward_with_kv method.
        architecture: Either FOUNDATION_ARCHITECTURE or BITNET_ARCHITECTURE.
        tokens: Input token sequence [batch=1, sequence].
        identity: CompatibilityIdentity for cache lookup/insertion.
        cache: PrefixCache instance for prefix storage/retrieval.
        codec: Optional TransformerSnapshotCodec for snapshot capture.
        max_seq_len: Maximum sequence length for validation.
        insert_enabled: Whether to attempt cache insertion after successful execution.
        insert_budget: Optional memory budget for cache insertion; uses model's
            codec default if not provided and codec is available.

    Returns:
        PrefixExecutionOutcome with mode, token counts, and optional insertion result.

    Raises:
        PrefixExecutionError: Validation failure, incompatible identity,
            context overflow, or invalid input tokens.
        PrefixExecutionCancelled: Explicit cancellation by caller.
    """
    if not isinstance(tokens, Tensor):
        raise PrefixExecutionError("tokens must be a torch.Tensor")
    if tokens.ndim != 2:
        raise PrefixExecutionError(
            f"tokens must be rank-2 [batch, sequence], got ndim={tokens.ndim}"
        )
    if tokens.size(0) != 1:
        raise PrefixExecutionError(
            f"tokens must have batch size 1, got {tokens.size(0)}"
        )
    if tokens.size(1) < 1:
        raise PrefixExecutionError("tokens sequence must be nonempty")
    if tokens.dtype != torch.long:
        raise PrefixExecutionError(f"tokens must be int64, got {tokens.dtype}")
    if (tokens < 0).any().item():
        raise PrefixExecutionError("tokens must be nonnegative")
    if architecture not in (FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE):
        raise PrefixExecutionError(f"unsupported architecture: {architecture!r}")
    if codec is not None and (codec.identity != identity):
        raise PrefixExecutionError(
            "snapshot codec is incompatible with request identity"
        )
    if (identity.adapter_identity is None) != (adapters is None):
        raise PrefixExecutionError(
            "adapter state does not match compatibility identity"
        )
    if max_seq_len is not None and tokens.size(1) > max_seq_len:
        raise PrefixExecutionError(
            f"token sequence length {tokens.size(1)} exceeds max_seq_len {max_seq_len}"
        )

    total_tokens = tokens.size(1)

    # Attempt cache lookup from longest to shortest prefix
    lease: PrefixLease | None = None
    try:
        # Flatten batch dimension for cache lookup
        token_list = [token for row in tokens.tolist() for token in row]
        lease = cache.lookup(identity, token_list)
    except Exception as error:
        raise PrefixExecutionError(f"cache.lookup failed: {error}") from error

    if lease is not None:
        # Exact or partial hit - use cached prefix
        matched = lease.prefix_length
        suffix_start = matched
        new_count = total_tokens - matched

        if new_count <= 0:
            # Exact hit: return restored state without model forward
            forked_state = _fork_lease(lease, architecture, identity, codec)
            return _exact_hit_outcome(forked_state, matched, total_tokens)

        # Partial hit: fork prefix, execute suffix
        forked_state = _fork_lease(lease, architecture, identity, codec)
        result = _execute_suffix(
            model, architecture, forked_state, tokens[:, suffix_start:], adapters
        )
        state = TransformerInferenceState.from_forward_result(
            identity, architecture, result[0], result[1]
        )
        outcome = _partial_hit_outcome(state, matched, new_count)
        if insert_enabled and codec is not None:
            outcome.insert_result = _attempt_insert(
                cache, identity, token_list, state, codec, insert_budget
            )
        return outcome

    # Cold miss: no compatible prefix found
    full_logits, full_cache = _full_prefill(model, tokens, adapters)
    state = TransformerInferenceState.from_forward_result(
        identity, architecture, full_logits, full_cache
    )
    outcome = _cold_miss_outcome(state, total_tokens)
    if insert_enabled and codec is not None:
        # Flatten for cache insertion
        token_ids = [token for row in tokens.tolist() for token in row]
        insertion_result = _attempt_insert(
            cache, identity, token_ids, state, codec, insert_budget
        )
        outcome.insert_result = insertion_result
    return outcome


def _fork_lease(
    lease: PrefixLease,
    architecture: str,
    identity: CompatibilityIdentity,
    codec: SnapshotCodec | None,
) -> TransformerInferenceState:
    """Fork a cached prefix lease into independent inference state.

    Returns state with final_position_logits for first generated token.
    """
    try:
        state = lease.fork()
        if not isinstance(state, TransformerInferenceState):
            raise PrefixExecutionError(
                "cache snapshot did not restore Transformer inference state"
            )
        if state.identity != identity or state.architecture != architecture:
            raise PrefixExecutionError("cached state identity or architecture mismatch")
        return state
    finally:
        lease.close()


def _execute_suffix(
    model: Any,
    architecture: str,
    forked_state: TransformerInferenceState,
    suffix_tokens: Tensor,
    adapters: dict[str, Any] | None,
) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]:
    """Execute only the uncached suffix using existing cached-suffix interface.

    The model's forward_with_kv returns extended KV state including both
    cached prefix and newly computed suffix. No manual concatenation required.
    """
    if suffix_tokens.size(1) < 1:
        raise PrefixExecutionError("suffix must contain at least one token")

    with torch.inference_mode():
        logits, new_cache = model.forward_with_kv(
            suffix_tokens,
            previous=forked_state.layers,
            adapters=adapters,
        )
        return logits, new_cache


def _full_prefill(
    model: Any,
    tokens: Tensor,
    adapters: dict[str, Any] | None,
) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]:
    """Perform ordinary full prefill without cache reuse."""
    max_seq_len = getattr(model.config, "max_seq_len", None)
    if max_seq_len is not None and tokens.size(1) > max_seq_len:
        raise PrefixExecutionError(
            f"token sequence length {tokens.size(1)} exceeds model max_seq_len {max_seq_len}"
        )

    with torch.inference_mode():
        return model.forward_with_kv(tokens, previous=None, adapters=adapters)


def _attempt_insert(
    cache: PrefixCache,
    identity: CompatibilityIdentity,
    token_ids: list[int],
    state: TransformerInferenceState,
    codec: SnapshotCodec,
    budget: MemoryBudget | None,
) -> InsertResult:
    """Attempt to insert completed prefix into cache.

    Returns InsertResult; caller may choose to suppress insertion failure logging.
    """
    if budget is not None and not codec.reservation_bytes(state).fits_within(
        budget.as_usage()
    ):
        return InsertResult.REJECTED_OVERSIZED
    return cache.insert(identity, token_ids, state, codec)


def _cold_miss_outcome(
    state: TransformerInferenceState, total_tokens: int
) -> PrefixExecutionOutcome:
    """Build outcome for cold miss path."""
    first_token = int(state.final_position_logits.argmax(dim=-1).item())
    return PrefixExecutionOutcome(
        mode="cold_miss",
        state=state,
        matched_tokens=0,
        new_tokens=total_tokens,
        first_token_id=first_token,
        logits_shape=state.final_position_logits.shape,
        kv_layers_count=len(state.layers),
    )


def _exact_hit_outcome(
    state: TransformerInferenceState,
    matched: int,
    total: int,
) -> PrefixExecutionOutcome:
    """Build outcome for exact hit path (zero model forwards)."""
    return PrefixExecutionOutcome(
        mode="exact_hit",
        state=state,
        matched_tokens=matched,
        new_tokens=0,
        first_token_id=int(state.final_position_logits.argmax(dim=-1).item()),
        logits_shape=state.final_position_logits.shape,
        kv_layers_count=len(state.layers),
    )


def _partial_hit_outcome(
    state: TransformerInferenceState,
    matched: int,
    new: int,
) -> PrefixExecutionOutcome:
    """Build outcome for partial hit path."""
    first_token = int(state.final_position_logits.argmax(dim=-1).item())
    return PrefixExecutionOutcome(
        mode="partial_hit",
        state=state,
        matched_tokens=matched,
        new_tokens=new,
        first_token_id=first_token,
        logits_shape=state.final_position_logits.shape,
        kv_layers_count=len(state.layers),
    )


__all__ = [
    "PrefixExecutionCancelled",
    "PrefixExecutionError",
    "PrefixExecutionOutcome",
    "prepare_prefix_execution",
]
