"""Load only the verified M59 dense checkpoint schema."""

import json
from dataclasses import asdict
from hashlib import sha256

import torch
from safetensors import safe_open
from safetensors.torch import save

from .foundation import ARCHITECTURE, Foundation, FoundationConfig


def state_fingerprint(state):
    """Use the training checkpoint format's canonical dense state digest."""
    fingerprint = sha256()
    for name, tensor in sorted(state.items()):
        fingerprint.update(save({name: tensor.detach().cpu().contiguous()}))
    return fingerprint.hexdigest()


def load_foundation(path, *, device="cpu") -> Foundation:
    config = FoundationConfig()
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = json.loads((file.metadata() or {}).get("checkpoint", "null"))
        if (
            not isinstance(metadata, dict)
            or metadata.get("kind") != "dense"
            or type(metadata.get("version")) is not int
            or metadata["version"] != 1
            or metadata.get("architecture") != ARCHITECTURE
        ):
            raise ValueError("Expected a dense bnnms-decoder-v1 version 1 checkpoint")
        raw_config = metadata.get("config")
        if (
            not isinstance(raw_config, dict)
            or any(type(value) is not int for value in raw_config.values())
            or raw_config != asdict(config)
        ):
            raise ValueError("Unsupported M59 foundation configuration")

        with torch.device("meta"):
            model = Foundation(config)
        expected = model.state_dict()
        missing = expected.keys() - set(file.keys())
        unexpected = set(file.keys()) - expected.keys()
        if missing or unexpected:
            raise ValueError(
                f"Invalid checkpoint tensors: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        schema = {
            name: [list(tensor.shape), "torch.float32"]
            for name, tensor in expected.items()
        }
        if metadata.get("tensors") != schema:
            raise ValueError(
                "Checkpoint tensor metadata disagrees with the architecture"
            )

        state = {}
        for name in sorted(expected):
            tensor = file.get_tensor(name)
            if tensor.shape != expected[name].shape or tensor.dtype != torch.float32:
                raise ValueError(f"Incompatible tensor shape or dtype: {name}")
            state[name] = tensor.clone()
        if state_fingerprint(state) != metadata.get("base_sha256"):
            raise ValueError("Checkpoint weight fingerprint mismatch")

    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device=device)
