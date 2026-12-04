"""Shared validation and staging helpers for model-level ragged decode.

The padded representation exists only during one forward call. Returned cache
states always own compact, unpadded per-member storage.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import TypeAlias

import torch
from torch import Tensor

LayerKV: TypeAlias = tuple[Tensor, Tensor]
AdapterSignature: TypeAlias = tuple[tuple[str, tuple], ...]


@dataclass(frozen=True)
class VariableLengthKVState:
    """One unpadded model cache tagged with its structural and adapter identity."""

    architecture: str
    config_signature: tuple
    adapter_signature: AdapterSignature
    layers: tuple[LayerKV, ...]


def model_config_signature(architecture: str, config) -> tuple:
    """Return a deterministic structural signature for a model configuration."""
    return (
        architecture,
        type(config).__module__,
        type(config).__qualname__,
        tuple((field.name, getattr(config, field.name)) for field in fields(config)),
    )


def _adapter_object_signature(branch) -> tuple:
    parameters_method = getattr(branch, "parameters", None)
    buffers_method = getattr(branch, "buffers", None)
    if callable(parameters_method):
        tensors = tuple(parameters_method())
        if callable(buffers_method):
            tensors += tuple(buffers_method())
    else:
        tensors = (
            tuple(value for value in vars(branch).values() if isinstance(value, Tensor))
            if hasattr(branch, "__dict__")
            else ()
        )
    tensor_signatures = []
    for tensor in tensors:
        try:
            data_ptr = tensor.data_ptr()
        except RuntimeError:
            data_ptr = None
        try:
            version = tensor._version
        except RuntimeError:
            version = None
        tensor_signatures.append(
            (
                id(tensor),
                data_ptr,
                version,
                str(tensor.dtype),
                str(tensor.device),
                tuple(tensor.shape),
            )
        )
    return (
        id(branch),
        type(branch).__module__,
        type(branch).__qualname__,
        getattr(branch, "scale", None),
        tuple(tensor_signatures),
    )


def validate_adapter_mapping(adapters, allowed_sites) -> AdapterSignature:
    """Validate the opt-in Foundation branch map and identify its live objects."""
    if adapters is None:
        return ()
    if not isinstance(adapters, Mapping):
        raise TypeError("adapters must be a mapping of supported attachment sites")
    allowed = set(allowed_sites)
    signature = []
    for site, branch in adapters.items():
        if not isinstance(site, str) or site not in allowed:
            raise ValueError(f"Unsupported adapter attachment site: {site!r}")
        if not callable(branch):
            raise TypeError(f"Adapter branch at {site!r} must be callable")
        signature.append((site, _adapter_object_signature(branch)))
    return tuple(sorted(signature))


def make_variable_length_state(
    layers: Sequence[LayerKV],
    *,
    architecture: str,
    config_signature: tuple,
    adapter_signature: AdapterSignature,
) -> VariableLengthKVState:
    """Create an isolated state from an already model-validated single-row cache."""
    owned_layers = tuple((key.clone(), value.clone()) for key, value in layers)
    return VariableLengthKVState(
        architecture=architecture,
        config_signature=config_signature,
        adapter_signature=adapter_signature,
        layers=owned_layers,
    )


def validate_single_token_input(
    tokens: Tensor,
    *,
    reference: Tensor,
    vocab_size: int,
    model_name: str,
) -> int:
    """Validate one int64 token and its model placement for every batch row."""
    if (
        not isinstance(tokens, Tensor)
        or tokens.layout != torch.strided
        or tokens.ndim != 2
        or not tokens.size(0)
        or tokens.size(1) != 1
    ):
        raise ValueError(f"Expected one token per {model_name} batch member")
    if tokens.dtype != torch.long or tokens.device != reference.device:
        raise ValueError(f"Tokens must be int64 on the {model_name} device")
    if torch.is_autocast_enabled(tokens.device.type):
        raise ValueError(f"Autocast is unsupported for {model_name} inference")
    if ((tokens < 0) | (tokens >= vocab_size)).any().item():
        raise ValueError(f"Token IDs must be within the {model_name} vocabulary")
    return tokens.size(0)


def validate_prefix_lengths(
    prefix_lengths: Tensor,
    *,
    batch_size: int,
    device: torch.device,
    max_seq_len: int,
) -> tuple[tuple[int, ...], int]:
    """Validate explicit int64 logical lengths and the one-token context bound."""
    if (
        not isinstance(prefix_lengths, Tensor)
        or prefix_lengths.layout != torch.strided
        or prefix_lengths.ndim != 1
        or prefix_lengths.shape != (batch_size,)
        or prefix_lengths.dtype != torch.long
        or prefix_lengths.device != device
    ):
        raise ValueError(
            "prefix_lengths must be an int64 vector matching the batch on the model device"
        )
    lengths = tuple(int(length) for length in prefix_lengths.detach().tolist())
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("prefix_lengths must contain positive logical lengths")
    if any(length + 1 > max_seq_len for length in lengths):
        raise ValueError("A member would exceed the model context limit")
    return lengths, max(lengths)


def pack_variable_length_states(
    states: Sequence[VariableLengthKVState],
    prefix_lengths: Tensor,
    *,
    architecture: str,
    config_signature: tuple,
    adapter_signature: AdapterSignature,
    layers: int,
    kv_heads: int,
    head_dim: int,
    max_seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    padding_value: float = 0.0,
) -> tuple[tuple[LayerKV, ...], tuple[int, ...], int]:
    """Pack tagged, unpadded single-row states into temporary right-padded KV."""
    if not isinstance(states, Sequence) or isinstance(states, (str, bytes)):
        raise TypeError("states must be a nonempty sequence of per-member caches")
    batch_size = len(states)
    if batch_size < 1:
        raise ValueError("states must be a nonempty sequence of per-member caches")
    lengths, padded_width = validate_prefix_lengths(
        prefix_lengths,
        batch_size=batch_size,
        device=device,
        max_seq_len=max_seq_len,
    )
    if type(padding_value) not in (int, float) or not math.isfinite(padding_value):
        raise ValueError("padding_value must be a finite number")
    try:
        max_finite = torch.finfo(dtype).max
    except TypeError as error:
        raise ValueError("Cache dtype must be floating point") from error
    if abs(float(padding_value)) > max_finite:
        raise ValueError("padding_value is not representable in the cache dtype")

    expected_signature = (architecture, config_signature, adapter_signature)
    for index, (state, length) in enumerate(zip(states, lengths, strict=True)):
        if not isinstance(state, VariableLengthKVState):
            raise TypeError(f"Member {index} is not a VariableLengthKVState")
        actual_signature = (
            state.architecture,
            state.config_signature,
            state.adapter_signature,
        )
        if actual_signature != expected_signature:
            raise ValueError(f"Member {index} cache architecture or adapter mismatch")
        if not isinstance(state.layers, tuple) or len(state.layers) != layers:
            raise ValueError(f"Member {index} cache has an invalid layer count")
        for layer_index, layer_state in enumerate(state.layers):
            if not isinstance(layer_state, tuple) or len(layer_state) != 2:
                raise ValueError(
                    f"Member {index} layer {layer_index} must contain key and value"
                )
            key, value = layer_state
            expected_shape = (1, kv_heads, length, head_dim)
            if (
                not isinstance(key, Tensor)
                or not isinstance(value, Tensor)
                or key.shape != expected_shape
                or value.shape != expected_shape
                or key.dtype != dtype
                or value.dtype != dtype
                or key.device != device
                or value.device != device
                or key.requires_grad
                or value.requires_grad
            ):
                raise ValueError(
                    f"Member {index} layer {layer_index} cache metadata is incompatible"
                )

    packed_layers = []
    for layer_index in range(layers):
        key_batch = torch.full(
            (batch_size, kv_heads, padded_width, head_dim),
            padding_value,
            dtype=dtype,
            device=device,
        )
        value_batch = torch.full_like(key_batch, padding_value)
        for row, (state, length) in enumerate(zip(states, lengths, strict=True)):
            key, value = state.layers[layer_index]
            key_batch[row : row + 1, :, :length, :].copy_(key)
            value_batch[row : row + 1, :, :length, :].copy_(value)
        packed_layers.append((key_batch, value_batch))
    return tuple(packed_layers), lengths, padded_width


def prefix_visibility_mask(
    lengths: tuple[int, ...], padded_width: int, *, device: torch.device
) -> Tensor:
    """Build [B,1,1,M+1] visibility for valid prefixes and each appended token."""
    length_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
    prefix_positions = torch.arange(padded_width, device=device)
    valid_prefix = prefix_positions.unsqueeze(0) < length_tensor.unsqueeze(1)
    own_new_token = torch.ones((len(lengths), 1), dtype=torch.bool, device=device)
    return torch.cat((valid_prefix, own_new_token), dim=1)[:, None, None, :]


def unpack_variable_length_cache(
    padded_layers: Sequence[LayerKV],
    lengths: tuple[int, ...],
    padded_width: int,
    *,
    architecture: str,
    config_signature: tuple,
    adapter_signature: AdapterSignature,
) -> tuple[VariableLengthKVState, ...]:
    """Extract each valid prefix and its new key into independently owned state."""
    batch_size = len(lengths)
    if not padded_layers:
        raise ValueError("Model returned no cache layers")
    expected_width = padded_width + 1
    for layer_index, (key, value) in enumerate(padded_layers):
        if (
            key.ndim != 4
            or value.shape != key.shape
            or key.shape[0] != batch_size
            or key.shape[2] != expected_width
        ):
            raise ValueError(
                f"Model returned invalid padded cache at layer {layer_index}"
            )

    member_layers = [[] for _ in lengths]
    for key, value in padded_layers:
        for row, length in enumerate(lengths):
            member_key = torch.cat(
                (
                    key[row : row + 1, :, :length, :],
                    key[row : row + 1, :, padded_width : padded_width + 1, :],
                ),
                dim=2,
            )
            member_value = torch.cat(
                (
                    value[row : row + 1, :, :length, :],
                    value[row : row + 1, :, padded_width : padded_width + 1, :],
                ),
                dim=2,
            )
            member_layers[row].append((member_key, member_value))
    return tuple(
        VariableLengthKVState(
            architecture=architecture,
            config_signature=config_signature,
            adapter_signature=adapter_signature,
            layers=tuple(layer_cache),
        )
        for layer_cache in member_layers
    )
