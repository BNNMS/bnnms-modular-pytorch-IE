"""Shared validation for the prototype checkpoint format."""

import torch

FORMAT_VERSION = 1


def positive_dimensions(**dimensions):
    for name, value in dimensions.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def read_checkpoint(path, kind, fields):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise TypeError("Checkpoint must contain a dictionary")
    version = data.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint version: {version!r}")
    if data.get("kind") != kind:
        raise ValueError(f"Expected a {kind} checkpoint")
    metadata = data.get("metadata")
    if not isinstance(metadata, dict) or metadata.keys() != fields:
        raise ValueError(f"Invalid {kind} checkpoint metadata fields")
    state = data.get("state_dict")
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a state_dict")
    return metadata, state


def restore_state(model, state):
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("Checkpoint state keys do not match the architecture")
    for name, tensor in state.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.device.type != "cpu"
            or not tensor.is_floating_point()
            or tensor.shape != expected[name].shape
        ):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    if len({tensor.dtype for tensor in state.values()}) != 1:
        raise ValueError("Checkpoint tensors must use a common dtype")
    model.load_state_dict(state, strict=True, assign=True)
