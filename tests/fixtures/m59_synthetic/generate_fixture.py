"""Regenerate the public, synthetic M59 test-only fixtures."""

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch
from reference_oracle import forward
from safetensors.torch import save, save_file

from bananamilkshakes.core.foundation import (
    Foundation,
    FoundationConfig,
    attachment_sites,
)

HERE = Path(__file__).resolve().parent
SEED = 260501
CONFIG = FoundationConfig()
TARGETS = list(attachment_sites(CONFIG))


def tensor_fingerprint(tensors):
    digest = sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(save({name: tensor.detach().cpu().contiguous()}))
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def new_base():
    generator = torch.Generator().manual_seed(SEED)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = Foundation(CONFIG).cpu().eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("norm.weight"):
            state[name] = torch.ones_like(tensor)
        else:
            fan_in = tensor.shape[-1] if tensor.ndim > 1 else tensor.numel()
            state[name] = torch.randn(tensor.shape, generator=generator) / fan_in**0.5
    return state


def new_modules(base_hash, tokenizer_hash):
    generator = torch.Generator().manual_seed(SEED + 1)
    residual, lora = {}, {}
    width, rank = 4, 6
    for site in TARGETS:
        for suffix, shape in (
            ("U", [width, CONFIG.width]),
            ("V", [width, CONFIG.width]),
            ("D", [CONFIG.width, width]),
        ):
            residual[f"{site}.{suffix}.weight"] = (
                torch.randn(shape, generator=generator) * 0.01
            )
        for suffix, shape in (
            ("A", [rank, CONFIG.width]),
            ("B", [CONFIG.width, rank]),
        ):
            lora[f"{site}.{suffix}.weight"] = (
                torch.randn(shape, generator=generator) * 0.01
            )

    residual_meta = {
        "kind": "residual-swiglu",
        "version": 1,
        "architecture": "bnnms-decoder-v1",
        "config": asdict(CONFIG),
        "base_sha256": base_hash,
        "tokenizer_sha256": tokenizer_hash,
        "targets": TARGETS,
        "tensors": {k: [list(v.shape), "torch.float32"] for k, v in residual.items()},
        "hidden_width": width,
    }
    residual_path = HERE / "synthetic-residual.safetensors"
    save_file(
        residual,
        residual_path,
        metadata={"checkpoint": json.dumps(residual_meta, sort_keys=True)},
    )
    residual_manifest = {
        "schema_version": 1,
        "module_id": "synthetic-residual",
        "module_version": 1,
        "module_type": "residual-swiglu",
        "architecture": {"id": "bnnms-decoder-v1", "config": asdict(CONFIG)},
        "base_sha256": base_hash,
        "tokenizer_sha256": tokenizer_hash,
        "hook_contract_version": 1,
        "weights": {
            "path": residual_path.name,
            "sha256": sha256(residual_path.read_bytes()).hexdigest(),
            "format": "safetensors",
            "dtype": "float32",
        },
        "hyperparameters": {"hidden_width": width},
        "sites": [
            {"id": site, "input_dim": CONFIG.width, "output_dim": CONFIG.width}
            for site in TARGETS
        ],
        "parameters": {key: list(value.shape) for key, value in residual.items()},
        "execution": "single-active",
        "cache_policy": "invalidate-on-active-change",
        "dependencies": [],
    }
    write_json(HERE / "synthetic-residual.module.json", residual_manifest)

    dimensions = [
        {"id": site, "input_dim": CONFIG.width, "output_dim": CONFIG.width}
        for site in TARGETS
    ]
    lora_path = HERE / "synthetic-lora.safetensors"
    save_file(
        lora,
        lora_path,
        metadata={
            "checkpoint": json.dumps(
                {
                    "kind": "lora",
                    "version": 1,
                    "architecture": "bnnms-decoder-v1",
                    "config": asdict(CONFIG),
                    "base_sha256": base_hash,
                    "tokenizer_sha256": tokenizer_hash,
                    "targets": TARGETS,
                    "tensors": {
                        k: [list(v.shape), "torch.float32"] for k, v in lora.items()
                    },
                    "rank": rank,
                    "alpha": float(rank),
                },
                sort_keys=True,
            )
        },
    )
    lora_meta = {
        "schema_version": 1,
        "module_id": "synthetic-lora",
        "module_version": 1,
        "module_type": "lora",
        "architecture": {"id": "bnnms-decoder-v1", "config": asdict(CONFIG)},
        "base_sha256": base_hash,
        "tokenizer_sha256": tokenizer_hash,
        "hook_contract_version": 1,
        "weights": {
            "path": lora_path.name,
            "sha256": sha256(lora_path.read_bytes()).hexdigest(),
            "format": "safetensors",
            "dtype": "float32",
        },
        "hyperparameters": {"rank": rank, "alpha": float(rank)},
        "sites": dimensions,
        "parameters": {k: list(v.shape) for k, v in lora.items()},
        "execution": "single-active",
        "cache_policy": "invalidate-on-active-change",
        "dependencies": [],
    }
    write_json(HERE / "synthetic-lora.json", lora_meta)
    return residual, lora, residual_path, lora_path


def main():
    torch.set_num_threads(1)
    state = new_base()
    config = asdict(CONFIG)
    schema = {k: [list(v.shape), "torch.float32"] for k, v in state.items()}
    base_hash = tensor_fingerprint(state)

    merges = [(107, 104)] + [(258 + index, 3) for index in range(1, 208)]
    tokenizer_path = HERE / "synthetic-tokenizer.json"
    write_json(tokenizer_path, {"bpe": {"kind": "bpe", "merges": merges}})
    tokenizer_hash = sha256(tokenizer_path.read_bytes()).hexdigest()

    base_path = HERE / "synthetic-foundation.safetensors"
    save_file(
        state,
        base_path,
        metadata={
            "checkpoint": json.dumps(
                {
                    "kind": "dense",
                    "version": 1,
                    "architecture": "bnnms-decoder-v1",
                    "config": config,
                    "tensors": schema,
                    "base_sha256": base_hash,
                },
                sort_keys=True,
            )
        },
    )

    residual, lora, residual_path, lora_path = new_modules(base_hash, tokenizer_hash)
    tokens = torch.tensor([[0, 107, 104, 7, 29, 42, 137, 4]], dtype=torch.long)
    tokens_long = (
        torch.arange(96, dtype=torch.long)[None, :] * 37 + 11
    ) % CONFIG.vocab_size
    baseline = forward(state, tokens, CONFIG)
    baseline_long = forward(state, tokens_long, CONFIG)
    residual_enabled = forward(
        state, tokens, CONFIG, adapter=("residual-swiglu", residual, 1.0)
    )
    residual_enabled_long = forward(
        state, tokens_long, CONFIG, adapter=("residual-swiglu", residual, 1.0)
    )
    lora_enabled = forward(state, tokens, CONFIG, adapter=("lora", lora, 1.0))
    lora_enabled_long = forward(state, tokens_long, CONFIG, adapter=("lora", lora, 1.0))

    metadata = {
        "base_checkpoint_sha256": sha256(base_path.read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_hash,
        "reference_oracle_sha256": sha256(
            (HERE / "reference_oracle.py").read_bytes()
        ).hexdigest(),
    }
    save_file(
        {
            "tokens": tokens,
            "tokens_long": tokens_long,
            "logits": baseline,
            "logits_long": baseline_long,
        },
        HERE / "synthetic-foundation-logits.safetensors",
        metadata=metadata,
    )
    residual_info = {
        **metadata,
        "adapter_sha256": sha256(residual_path.read_bytes()).hexdigest(),
    }
    save_file(
        {
            "tokens": tokens,
            "tokens_long": tokens_long,
            "baseline": baseline,
            "enabled": residual_enabled,
            "enabled_long": residual_enabled_long,
            "disabled": baseline.clone(),
            "detached": baseline.clone(),
        },
        HERE / "synthetic-residual-logits.safetensors",
        metadata=residual_info,
    )
    lora_info = {
        **metadata,
        "adapter_sha256": sha256(lora_path.read_bytes()).hexdigest(),
    }
    save_file(
        {
            "tokens": tokens,
            "tokens_long": tokens_long,
            "baseline": baseline,
            "enabled": lora_enabled,
            "enabled_long": lora_enabled_long,
            "disabled": baseline.clone(),
            "detached": baseline.clone(),
        },
        HERE / "synthetic-lora-logits.safetensors",
        metadata=lora_info,
    )
    write_json(
        HERE / "provenance.json",
        {
            "purpose": "synthetic test-only data; not trained, copied, or derived from a production checkpoint",
            "generator": "generate_fixture.py",
            "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "oracle": "reference_oracle.py",
            "oracle_sha256": metadata["reference_oracle_sha256"],
            "seed": SEED,
            "torch_version": torch.__version__,
            "architecture": "bnnms-decoder-v1",
            "config": config,
            "foundation_tensor_fingerprint": base_hash,
            "tokenizer_sha256": tokenizer_hash,
            "artifacts": {
                path.name: sha256(path.read_bytes()).hexdigest()
                for path in sorted(HERE.iterdir())
                if path.is_file() and path.name != "provenance.json"
            },
            "oracle_description": "independent functional reference implementation in this fixture directory",
        },
    )
    for path in HERE.iterdir():
        if path.is_file():
            os.chmod(path, 0o644)
    print("Wrote deterministic synthetic fixtures to", HERE)


if __name__ == "__main__":
    main()
