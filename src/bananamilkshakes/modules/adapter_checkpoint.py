"""Load portable adapter manifests and legacy upstream checkpoints."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import load

from ..core.foundation import ARCHITECTURE, Foundation, attachment_sites
from ..core.foundation_checkpoint import state_fingerprint
from .lora import LoRA
from .module_manifest import (
    TYPES,
    is_hash,
    read_json,
    read_module_manifest,
    validate_hyperparameters,
)
from .residual_swiglu import ResidualSwiGLU


@dataclass(frozen=True)
class AdapterInfo:
    name: str
    kind: str
    version: int
    architecture: str
    base_sha256: str
    checkpoint_sha256: str
    tokenizer_sha256: str | None
    sites: tuple[str, ...]
    hidden_width: int | None = None
    rank: int | None = None
    alpha: float | None = None
    module_id: str | None = None


def artifact_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _tensor_spec(kind, targets, hyperparameters, model):
    if (
        not isinstance(targets, list)
        or not targets
        or any(
            not isinstance(site, str) or site not in attachment_sites(model.config)
            for site in targets
        )
    ):
        raise ValueError("Unsupported adapter attachment site")
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate adapter attachment site")

    expected = {}
    dimensions = []
    for site in targets:
        projection = model.get_submodule(site)
        if (
            not isinstance(projection, torch.nn.Linear)
            or projection.weight.dtype != torch.float32
        ):
            raise ValueError(f"Expected an FP32 linear projection at {site}")
        inputs, outputs = projection.in_features, projection.out_features
        dimensions.append({"id": site, "input_dim": inputs, "output_dim": outputs})
        if kind == "residual-swiglu":
            width = hyperparameters["hidden_width"]
            matrices = {
                "U": [width, inputs],
                "V": [width, inputs],
                "D": [outputs, width],
            }
        else:
            rank = hyperparameters["rank"]
            matrices = {"A": [rank, inputs], "B": [outputs, rank]}
        expected.update(
            {f"{site}.{name}.weight": shape for name, shape in matrices.items()}
        )
    return expected, dimensions


def _identities(info, model, tokenizer_sha256, expected_tokenizer_sha256):
    config = info.get("config")
    if (
        not isinstance(config, dict)
        or any(type(value) is not int for value in config.values())
        or config != asdict(model.config)
    ):
        raise ValueError("Adapter model configuration mismatch")
    if info.get("base_sha256") != state_fingerprint(model.state_dict()):
        raise ValueError("Adapter base fingerprint mismatch")
    for identity in (info.get("tokenizer_sha256"), expected_tokenizer_sha256):
        if identity is not None and (
            not is_hash(identity) or identity != tokenizer_sha256
        ):
            raise ValueError("Adapter tokenizer fingerprint mismatch")


def _embedded_info(raw):
    # Safetensors validates the container before this header is inspected.
    header_size = int.from_bytes(raw[:8], "little")
    header = read_json(raw[8 : 8 + header_size].decode("utf-8"))
    encoded = header.get("__metadata__", {}).get("checkpoint")
    return None if encoded is None else read_json(encoded)


def load_adapter_checkpoint(
    name: str,
    path,
    model: Foundation,
    *,
    tokenizer_sha256,
    expected_tokenizer_sha256,
    manifest=False,
):
    module, weights = read_module_manifest(path) if manifest else (None, Path(path))
    raw = weights.read_bytes()
    digest = sha256(raw).hexdigest()
    if module is not None and digest != module["weights"]["sha256"]:
        raise ValueError("Adapter weight SHA-256 checksum mismatch")
    state = load(raw)
    embedded = _embedded_info(raw)

    if module is None:
        info = embedded
    else:
        info = {
            "kind": module["module_type"],
            "version": module["module_version"],
            "architecture": module["architecture"]["id"],
            "config": module["architecture"]["config"],
            "base_sha256": module["base_sha256"],
            "tokenizer_sha256": module["tokenizer_sha256"],
            "targets": [entry["id"] for entry in module["sites"]],
            "tensors": {
                key: [shape, "torch.float32"]
                for key, shape in module["parameters"].items()
            },
            **module["hyperparameters"],
        }

    if (
        not isinstance(info, dict)
        or not isinstance(info.get("kind"), str)
        or info["kind"] not in TYPES
        or type(info.get("version")) is not int
        or info["version"] != 1
        or info.get("architecture") != ARCHITECTURE
    ):
        raise ValueError(
            "Expected a bnnms-decoder-v1 residual-swiglu or lora version 1 manifest"
        )
    _identities(info, model, tokenizer_sha256, expected_tokenizer_sha256)
    kind = info["kind"]
    fields = ("hidden_width",) if kind == "residual-swiglu" else ("rank", "alpha")
    hyperparameters = {field: info.get(field) for field in fields}
    validate_hyperparameters(kind, hyperparameters)
    targets = info.get("targets")
    expected, dimensions = _tensor_spec(kind, targets, hyperparameters, model)
    if module is not None:
        if module["sites"] != dimensions:
            raise ValueError("Adapter attachment site dimensions mismatch")
        if embedded is not None:
            _check_embedded(embedded, info)
    actual_keys = state.keys()
    if actual_keys != expected.keys():
        raise ValueError(
            f"Adapter tensor keys mismatch: missing={sorted(expected.keys() - actual_keys)}, "
            f"unexpected={sorted(actual_keys - expected.keys())}"
        )
    if info.get("tensors") != {
        key: [shape, "torch.float32"] for key, shape in expected.items()
    }:
        raise ValueError("Adapter tensor manifest mismatch")
    for key, shape in expected.items():
        tensor = state[key]
        if list(tensor.shape) != shape or tensor.dtype != torch.float32:
            raise ValueError(f"Adapter tensor shape or dtype mismatch: {key}")

    branches = {}
    for site in targets:
        if kind == "residual-swiglu":
            branches[site] = ResidualSwiGLU(
                *(state[f"{site}.{matrix}.weight"] for matrix in ("U", "V", "D"))
            )
        else:
            branches[site] = LoRA(
                state[f"{site}.A.weight"],
                state[f"{site}.B.weight"],
                info["alpha"] / info["rank"],
            )

    return AdapterInfo(
        name or module["module_id"],
        kind,
        1,
        ARCHITECTURE,
        info["base_sha256"],
        digest,
        info.get("tokenizer_sha256") or expected_tokenizer_sha256,
        tuple(targets),
        hidden_width=info.get("hidden_width") if kind == "residual-swiglu" else None,
        rank=info.get("rank") if kind == "lora" else None,
        alpha=info.get("alpha") if kind == "lora" else None,
        module_id=None if module is None else module["module_id"],
    ), branches


def _check_embedded(embedded, info):
    if not isinstance(embedded, dict):
        raise TypeError("Invalid embedded checkpoint metadata")
    for key, value in info.items():
        if key == "tokenizer_sha256" and key not in embedded:
            continue
        if embedded.get(key) != value:
            raise ValueError(
                f"Embedded checkpoint metadata disagrees with module manifest: {key}"
            )
