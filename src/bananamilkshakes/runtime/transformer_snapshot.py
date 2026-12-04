"""Snapshot codec for the engine's Foundation and BitNet KV states.

The generic prefix cache remains unaware of PyTorch tensors. This module owns the
architecture-specific validation, tensor-storage copy, fork, and release rules.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from .prefix_cache import (
    CompatibilityIdentity,
    MemoryUsage,
    OpaqueSnapshot,
)

FOUNDATION_ARCHITECTURE = "bnnms-decoder-v1"
BITNET_ARCHITECTURE = "bitnet-b1.58-2B-4T"
TRANSFORMER_STATE_FORMAT = "transformer-kv-v1"


@dataclass(frozen=True)
class TransformerInferenceState:
    """Session-owned cache state supplied to or returned by the codec.

    ``layers`` uses the model API's per-layer ``(key, value)`` structure. The
    ``final_position_logits`` tensor is the logits for the final cached token,
    needed to select the first generated token after an exact-prefix hit.
    """

    identity: CompatibilityIdentity
    architecture: str
    layers: tuple[tuple[Tensor, Tensor], ...]
    final_position_logits: Tensor

    @classmethod
    def from_forward_result(
        cls,
        identity: CompatibilityIdentity,
        architecture: str,
        logits: Tensor,
        layers: tuple[tuple[Tensor, Tensor], ...],
    ) -> TransformerInferenceState:
        """Create ready-to-generate state from a model's normal forward result."""
        if not isinstance(logits, Tensor) or logits.ndim != 3 or logits.size(1) < 1:
            raise ValueError("logits must be nonempty [batch, sequence, vocabulary]")
        return cls(
            identity=identity,
            architecture=architecture,
            layers=tuple(tuple(layer) for layer in layers),
            final_position_logits=logits[:, -1:, :],
        )


@dataclass(frozen=True)
class TransformerSnapshotMetadata:
    """Read-only execution metadata. No tensor handles are exposed."""

    identity: CompatibilityIdentity
    architecture: str
    batch_size: int
    layer_count: int
    prefix_length: int
    query_heads: int
    kv_heads: int
    head_dim: int
    vocab_size: int
    dtype: torch.dtype
    device: torch.device
    layout_id: str
    final_logits_stored: bool


@dataclass(frozen=True)
class _TensorGroup:
    device: torch.device
    dtype: torch.dtype
    element_size: int
    minimum_offset: int
    maximum_offset: int
    members: tuple[tuple[int, Tensor], ...]

    @property
    def storage_elements(self) -> int:
        return self.maximum_offset - self.minimum_offset

    @property
    def storage_bytes(self) -> int:
        return self.storage_elements * self.element_size


class _SnapshotPayload:
    """Private mutable holder that lets release drop all cache-owned references."""

    def __init__(
        self,
        layers: tuple[tuple[Tensor, Tensor], ...],
        logits: Tensor,
        roots: tuple[Tensor, ...],
    ):
        self._lock = threading.Lock()
        self._layers = layers
        self._logits: Tensor | None = logits
        self._roots = roots
        self._released = False

    def borrow(
        self,
    ) -> tuple[tuple[tuple[Tensor, Tensor], ...], Tensor, tuple[Tensor, ...]]:
        with self._lock:
            if self._released or self._logits is None:
                raise RuntimeError("Transformer snapshot has been released")
            return self._layers, self._logits, self._roots

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            self._layers = ()
            self._logits = None
            self._roots = ()


@dataclass(frozen=True)
class _TransformerSnapshot(OpaqueSnapshot):
    metadata: TransformerSnapshotMetadata
    _payload: _SnapshotPayload = field(repr=False, compare=False)


class TransformerSnapshotCodec:
    """Copy/fork codec for single-sequence Foundation and BitNet KV state.

    Foundation caches use all query heads as KV heads. BitNet caches use compact
    ``num_key_value_heads`` tensors. Both are represented in logical BHTD order.
    Tensor strides and shared storage relationships are preserved by copying the
    referenced storage envelope once per unique backing storage.
    """

    def __init__(
        self,
        identity: CompatibilityIdentity,
        *,
        architecture: str,
        layer_count: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        vocab_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        max_seq_len: int,
    ):
        if not isinstance(identity, CompatibilityIdentity):
            raise TypeError("identity must be a CompatibilityIdentity")
        if architecture not in (FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE):
            raise ValueError(f"Unsupported Transformer architecture: {architecture!r}")
        for name, value in (
            ("layer_count", layer_count),
            ("query_heads", query_heads),
            ("kv_heads", kv_heads),
            ("head_dim", head_dim),
            ("vocab_size", vocab_size),
            ("max_seq_len", max_seq_len),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if query_heads % kv_heads:
            raise ValueError("query_heads must be divisible by kv_heads")
        if architecture == FOUNDATION_ARCHITECTURE and query_heads != kv_heads:
            raise ValueError("Foundation KV layout must retain every attention head")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        resolved_device = torch.device(device)
        if resolved_device.type not in {"cpu", "cuda"}:
            raise ValueError("Transformer snapshots support CPU and CUDA/HIP devices")
        if resolved_device.type == "cuda" and resolved_device.index is None:
            raise ValueError(
                "Use an indexed CUDA/HIP device for snapshot compatibility"
            )
        if identity.placement != str(resolved_device):
            raise ValueError("identity.placement must match the codec device")
        if identity.state_format != TRANSFORMER_STATE_FORMAT:
            raise ValueError(
                f"state_format must be {TRANSFORMER_STATE_FORMAT!r} for this codec"
            )

        self._identity = identity
        self._architecture = architecture
        self._layer_count = layer_count
        self._query_heads = query_heads
        self._kv_heads = kv_heads
        self._head_dim = head_dim
        self._vocab_size = vocab_size
        self._dtype = dtype
        self._device = resolved_device
        self._max_seq_len = max_seq_len
        self._layout_id = self.layout_id(
            architecture,
            layer_count,
            query_heads,
            kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            dtype,
        )
        if identity.state_layout != self._layout_id:
            raise ValueError(
                "identity.state_layout does not match the configured Transformer layout"
            )

    @staticmethod
    def layout_id(
        architecture: str,
        layer_count: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        vocab_size: int,
        max_seq_len: int,
        dtype: torch.dtype,
    ) -> str:
        """Return canonical architecture, shape, context, and dtype identity."""
        return (
            f"{architecture}:bhtd:q{query_heads}:kv{kv_heads}:d{head_dim}:"
            f"layers{layer_count}:vocab{vocab_size}:ctx{max_seq_len}:"
            f"dtype{dtype}:v1"
        )

    @property
    def identity(self) -> CompatibilityIdentity:
        """Identity this codec instance is configured to capture."""
        return self._identity

    @property
    def architecture(self) -> str:
        return self._architecture

    @property
    def layout(self) -> str:
        return self._layout_id

    def reservation_bytes(self, state: Any) -> MemoryUsage:
        tensors, _prefix_length = self._validate_state(state)
        groups = self._storage_groups(tensors)
        total = sum(group.storage_bytes for group in groups)
        if self._device.type == "cpu":
            return MemoryUsage(cpu_bytes=total)
        return MemoryUsage(gpu_bytes=total)

    def capture(self, state: Any) -> OpaqueSnapshot:
        tensors, prefix_length = self._validate_state(state)
        copied, roots = self._copy_tensor_set(tensors)
        layers, final_logits = self._unpack_copied(copied)
        metadata = TransformerSnapshotMetadata(
            identity=self._identity,
            architecture=self._architecture,
            batch_size=1,
            layer_count=self._layer_count,
            prefix_length=prefix_length,
            query_heads=self._query_heads,
            kv_heads=self._kv_heads,
            head_dim=self._head_dim,
            vocab_size=self._vocab_size,
            dtype=self._dtype,
            device=self._device,
            layout_id=self._layout_id,
            final_logits_stored=True,
        )
        return _TransformerSnapshot(
            metadata=metadata,
            _payload=_SnapshotPayload(layers, final_logits, roots),
        )

    def accounted_bytes(self, snapshot: OpaqueSnapshot) -> MemoryUsage:
        typed_snapshot = self._validate_snapshot(snapshot)
        _layers, _logits, roots = typed_snapshot._payload.borrow()
        total = self._unique_storage_bytes(roots)
        if self._device.type == "cpu":
            return MemoryUsage(cpu_bytes=total)
        return MemoryUsage(gpu_bytes=total)

    def fork(self, snapshot: OpaqueSnapshot) -> TransformerInferenceState:
        typed_snapshot = self._validate_snapshot(snapshot)
        layers, logits, _roots = typed_snapshot._payload.borrow()
        flat = [tensor for layer in layers for tensor in layer]
        flat.append(logits)
        copied, _roots = self._copy_tensor_set(flat)
        forked_layers, forked_logits = self._unpack_copied(copied)
        return TransformerInferenceState(
            identity=self._identity,
            architecture=self._architecture,
            layers=forked_layers,
            final_position_logits=forked_logits,
        )

    def release(self, snapshot: OpaqueSnapshot) -> None:
        typed_snapshot = self._validate_snapshot(snapshot)
        typed_snapshot._payload.release()

    def metadata(self, snapshot: OpaqueSnapshot) -> TransformerSnapshotMetadata:
        """Return immutable metadata only, never cache-owned tensor handles."""
        return self._validate_snapshot(snapshot).metadata

    def _validate_snapshot(self, snapshot: OpaqueSnapshot) -> _TransformerSnapshot:
        if not isinstance(snapshot, _TransformerSnapshot):
            raise TypeError("snapshot was not created by a TransformerSnapshotCodec")
        metadata = snapshot.metadata
        expected = (
            self._identity,
            self._architecture,
            self._layer_count,
            self._query_heads,
            self._kv_heads,
            self._head_dim,
            self._vocab_size,
            self._dtype,
            self._device,
            self._layout_id,
        )
        actual = (
            metadata.identity,
            metadata.architecture,
            metadata.layer_count,
            metadata.query_heads,
            metadata.kv_heads,
            metadata.head_dim,
            metadata.vocab_size,
            metadata.dtype,
            metadata.device,
            metadata.layout_id,
        )
        if actual != expected:
            raise ValueError("Transformer snapshot metadata is incompatible with codec")
        return snapshot

    def _validate_state(self, state: Any) -> tuple[list[Tensor], int]:
        if not isinstance(state, TransformerInferenceState):
            raise TypeError("state must be a TransformerInferenceState")
        if state.identity != self._identity:
            raise ValueError("state compatibility identity does not match codec")
        if state.architecture != self._architecture:
            raise ValueError("state architecture does not match codec")
        if (
            not isinstance(state.layers, (tuple, list))
            or len(state.layers) != self._layer_count
        ):
            raise ValueError("Expected one K/V pair for every configured layer")

        tensors: list[Tensor] = []
        prefix_length: int | None = None
        for layer_index, layer in enumerate(state.layers):
            if not isinstance(layer, (tuple, list)) or len(layer) != 2:
                raise ValueError(f"Layer {layer_index} must contain key and value")
            key, value = layer
            self._validate_tensor(key, rank=4, name=f"layer {layer_index} key")
            self._validate_tensor(value, rank=4, name=f"layer {layer_index} value")
            if key.shape != value.shape:
                raise ValueError(f"Layer {layer_index} key/value shapes differ")
            batch, heads, length, width = key.shape
            if batch != 1:
                raise ValueError("Transformer snapshots support batch size one only")
            if heads != self._kv_heads or width != self._head_dim:
                raise ValueError(
                    f"Layer {layer_index} has an incompatible KV-head layout"
                )
            if prefix_length is None:
                prefix_length = length
            elif length != prefix_length:
                raise ValueError("All layers must have the same cached sequence length")
            tensors.extend((key, value))

        if prefix_length is None or prefix_length < 1:
            raise ValueError("Transformer cache must contain at least one token")
        if prefix_length > self._max_seq_len:
            raise ValueError("Cached prefix exceeds the configured context limit")

        logits = state.final_position_logits
        self._validate_tensor(logits, rank=3, name="final-position logits")
        if logits.shape != (1, 1, self._vocab_size):
            raise ValueError("final_position_logits must have shape [1, 1, vocab_size]")
        tensors.append(logits)
        self._storage_groups(tensors)
        return tensors, prefix_length

    def _validate_tensor(self, tensor: Any, *, rank: int, name: str) -> None:
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.ndim != rank:
            raise ValueError(f"{name} must have rank {rank}")
        if tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError(f"{name} must be a non-quantized strided tensor")
        if tensor.device != self._device:
            raise ValueError(f"{name} device does not match codec device")
        if tensor.dtype != self._dtype:
            raise ValueError(f"{name} dtype does not match codec dtype")
        if any(size <= 0 for size in tensor.shape):
            raise ValueError(f"{name} dimensions must be nonzero")

    @staticmethod
    def _has_internal_overlap(tensor: Tensor) -> bool:
        extent = 1
        dimensions = sorted(
            (stride, size)
            for stride, size in zip(tensor.stride(), tensor.shape, strict=True)
            if size > 1
        )
        for stride, size in dimensions:
            if stride < extent:
                return True
            extent += (size - 1) * stride
        return False

    def _storage_groups(self, tensors: list[Tensor]) -> tuple[_TensorGroup, ...]:
        groups: dict[tuple[str, int | None, int], dict[str, Any]] = {}
        for index, tensor in enumerate(tensors):
            if self._has_internal_overlap(tensor):
                raise ValueError("Overlapping tensor strides are unsupported")
            storage = tensor.untyped_storage()
            element_size = tensor.element_size()
            storage_bytes = storage.nbytes()
            if storage_bytes % element_size:
                raise ValueError("Tensor storage size is not divisible by element size")
            storage_elements = storage_bytes // element_size
            offset = tensor.storage_offset()
            extent = sum(
                (size - 1) * stride
                for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
            )
            end = offset + extent + 1
            if offset < 0 or end > storage_elements:
                raise ValueError("Tensor view extends outside its backing storage")
            key = (tensor.device.type, tensor.device.index, storage.data_ptr())
            group = groups.get(key)
            if group is None:
                groups[key] = {
                    "device": tensor.device,
                    "dtype": tensor.dtype,
                    "element_size": element_size,
                    "minimum_offset": offset,
                    "maximum_offset": end,
                    "members": [(index, tensor)],
                }
            else:
                if group["dtype"] != tensor.dtype or group["device"] != tensor.device:
                    raise ValueError(
                        "Shared tensor storage has incompatible dtype/device"
                    )
                group["minimum_offset"] = min(group["minimum_offset"], offset)
                group["maximum_offset"] = max(group["maximum_offset"], end)
                group["members"].append((index, tensor))

        return tuple(
            _TensorGroup(
                device=group["device"],
                dtype=group["dtype"],
                element_size=group["element_size"],
                minimum_offset=group["minimum_offset"],
                maximum_offset=group["maximum_offset"],
                members=tuple(group["members"]),
            )
            for group in groups.values()
        )

    def _copy_tensor_set(
        self, tensors: list[Tensor]
    ) -> tuple[list[Tensor], tuple[Tensor, ...]]:
        groups = self._storage_groups(tensors)
        copied: list[Tensor | None] = [None] * len(tensors)
        roots: list[Tensor] = []
        with torch.no_grad():
            for group in groups:
                root = torch.zeros(
                    (group.storage_elements,),
                    dtype=group.dtype,
                    device=group.device,
                )
                roots.append(root)
                storage = root.untyped_storage()
                for index, source in group.members:
                    view = torch.empty(0, dtype=group.dtype, device=group.device)
                    view.set_(
                        storage,
                        source.storage_offset() - group.minimum_offset,
                        tuple(source.shape),
                        tuple(source.stride()),
                    )
                    view.copy_(source)
                    copied[index] = view
        if any(tensor is None for tensor in copied):
            raise RuntimeError("Internal tensor-copy plan was incomplete")
        return [tensor for tensor in copied if tensor is not None], tuple(roots)

    def _unpack_copied(
        self, copied: list[Tensor]
    ) -> tuple[tuple[tuple[Tensor, Tensor], ...], Tensor]:
        layer_tensors = copied[:-1]
        layers = tuple(
            (layer_tensors[index * 2], layer_tensors[index * 2 + 1])
            for index in range(self._layer_count)
        )
        return layers, copied[-1]

    @staticmethod
    def _unique_storage_bytes(roots: tuple[Tensor, ...]) -> int:
        seen: set[tuple[str, int | None, int]] = set()
        total = 0
        for root in roots:
            storage = root.untyped_storage()
            key = (root.device.type, root.device.index, storage.data_ptr())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
        return total


__all__ = [
    "BITNET_ARCHITECTURE",
    "FOUNDATION_ARCHITECTURE",
    "TRANSFORMER_STATE_FORMAT",
    "TransformerInferenceState",
    "TransformerSnapshotCodec",
    "TransformerSnapshotMetadata",
]
