"""Local, frozen Qwen3 foundation loading for modular inference."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save

ARCHITECTURE = "transformers-qwen3"
PORTABLE_IDENTITY_FORMAT = 1
TOKENIZER_ASSETS = (
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "merges.txt",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
)


def canonical_qwen3_json(value) -> bytes:
    """Serialize portable identity JSON exactly as the training reference does."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def qwen3_portable_identity_fingerprint(identity: dict) -> str:
    return sha256(canonical_qwen3_json(identity)).hexdigest()


def portable_qwen3_foundation_identity(
    path: str | Path, dense_fingerprint: str, *, file_hashes: dict | None = None
) -> dict:
    """Build the training-compatible path-free identity for the local bundle."""
    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in config.get(
        "architectures", []
    ):
        raise ValueError("Expected a local Qwen3ForCausalLM foundation")
    if not isinstance(dense_fingerprint, str) or not re_full_sha256(dense_fingerprint):
        raise ValueError("A dense foundation tensor fingerprint is required")
    weight_path = path / "model.safetensors"
    if not weight_path.is_file():
        raise ValueError("Portable Qwen3 identity requires model.safetensors")
    required = {"tokenizer.json", "tokenizer_config.json"}
    if any(not (path / name).is_file() for name in required):
        raise ValueError("Portable Qwen3 identity requires local tokenizer assets")
    file_hashes = file_hashes or {}
    return {
        "format": PORTABLE_IDENTITY_FORMAT,
        "architecture": ARCHITECTURE,
        "model_type": config["model_type"],
        "config": config,
        "config_sha256": sha256(canonical_qwen3_json(config)).hexdigest(),
        "weight_files": [
            {
                "name": "model.safetensors",
                "sha256": file_hashes.get("model.safetensors")
                or _file_sha256(weight_path),
            }
        ],
        "tokenizer_assets": [
            {
                "name": name,
                "sha256": file_hashes.get(name) or _file_sha256(path / name),
            }
            for name in TOKENIZER_ASSETS
            if (path / name).is_file()
        ],
        "dense_fingerprint": dense_fingerprint,
    }


def re_full_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identify_qwen3_foundation(path: str | Path) -> dict:
    """Return the exact path-sensitive identity used by the training project."""
    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in config.get(
        "architectures", []
    ):
        raise ValueError("Expected a local Qwen3ForCausalLM foundation")
    files = {
        name: _file_sha256(path / name)
        for name in (
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    }
    return {
        "architecture": ARCHITECTURE,
        "model_type": config["model_type"],
        "config": config,
        "files": files,
        "path": str(path),
    }


def qwen3_state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    """Match training.checkpoints._fingerprint byte for byte."""
    digest = sha256()
    for name, tensor in sorted(state.items()):
        dense = tensor.detach().cpu().contiguous()
        digest.update(save({name: dense}))
    return digest.hexdigest()


def qwen3_dense_state(model) -> dict[str, torch.Tensor]:
    """Return canonical dense names while excluding installed residual branches."""
    state = dict(model.state_dict())
    for name, module in model.named_modules():
        if not getattr(module, "_bnnms_qwen3_dispatcher", False):
            continue
        for key in module.state_dict():
            state.pop(f"{name}.{key}", None)
        for key, tensor in module.base.state_dict().items():
            state[f"{name}.{key}"] = tensor
    return state


def qwen3_dense_fingerprint(model) -> str:
    return qwen3_state_fingerprint(qwen3_dense_state(model))


def qwen3_tensor_spec(state: dict[str, torch.Tensor]) -> dict:
    return {
        name: [list(tensor.shape), str(tensor.dtype)] for name, tensor in state.items()
    }


def verify_qwen3_manifest(identity: dict, manifest_path: str | Path) -> None:
    manifest_path = Path(manifest_path)
    payload = manifest_path.read_bytes()
    seal = (
        manifest_path.with_suffix(manifest_path.suffix + ".sha256")
        .read_text()
        .split()[0]
    )
    if sha256(payload).hexdigest() != seal or json.loads(payload) != identity:
        raise ValueError("Local Qwen3 foundation does not match its sealed manifest")


def load_qwen3_foundation(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load a local Qwen3 checkpoint without remote code or foundation mutation."""
    if dtype is not torch.bfloat16:
        raise ValueError("Qwen3 foundation weights must remain bfloat16")
    try:
        from transformers import Qwen3ForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional qwen dependency to load Qwen3"
        ) from exc

    identity = identify_qwen3_foundation(path)
    model = Qwen3ForCausalLM.from_pretrained(
        identity["path"],
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
    )
    if model.config.model_type != "qwen3" or not all(
        parameter.dtype is torch.bfloat16 for parameter in model.parameters()
    ):
        raise ValueError("Loaded Qwen3 foundation does not match the BF16 checkpoint")
    model.requires_grad_(False)
    model.eval()
    # Training hashes the unwrapped dense state before moving or attaching modules.
    fingerprint = qwen3_state_fingerprint(model.state_dict())
    model._bnnms_foundation_identity = identity
    model._bnnms_foundation_fingerprint = fingerprint
    portable_identity = portable_qwen3_foundation_identity(
        path, fingerprint, file_hashes=identity["files"]
    )
    model._bnnms_portable_foundation_identity = portable_identity
    model._bnnms_portable_foundation_identity_fingerprint = (
        qwen3_portable_identity_fingerprint(portable_identity)
    )
    model.to(device)
    return model


def load_qwen3_tokenizer(path: str | Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional qwen dependency to load the Qwen tokenizer"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(path).resolve()), local_files_only=True, trust_remote_code=False
    )
    if not tokenizer.chat_template:
        raise ValueError("The local Qwen tokenizer has no chat template")
    return tokenizer
