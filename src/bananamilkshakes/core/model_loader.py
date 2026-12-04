"""Dispatch known foundation checkpoint formats without changing their loaders."""

import json
from pathlib import Path

from .bitnet import load_bitnet
from .foundation_checkpoint import load_foundation


def load_model(path, *, device="cpu", backend="reference"):
    path = Path(path)
    config_path = (
        path / "config.json" if path.is_dir() else path.with_name("config.json")
    )
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("model_type") == "bitnet":
            return load_bitnet(path, device=device, backend=backend)
        if config.get("model_type") != "bnnms-decoder-v1":
            raise ValueError(
                f"Unsupported model architecture: {config.get('model_type')!r}"
            )
    if backend != "reference":
        raise ValueError("Packed execution backends are only supported for BitNet")
    if path.is_dir():
        path = path / "control-5901.safetensors"
        if not path.is_file():
            raise ValueError(
                "Expected a BitNet model directory or BNNMS foundation bundle"
            )
    return load_foundation(path, device=device)
