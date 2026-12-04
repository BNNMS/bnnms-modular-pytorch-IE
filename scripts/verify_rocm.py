"""Run lightweight IE-004 checks on a ROCm host (or exercise the harness on CPU)."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from bananamilkshakes.core.foundation_checkpoint import (
    load_foundation,
    state_fingerprint,
)
from bananamilkshakes.runtime.inference import CacheState, InferenceSession
from bananamilkshakes.runtime.parity import compare_logits

ROOT = Path(__file__).resolve().parents[1] / "reference"


def rocm_device():
    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("PyTorch ROCm GPU unavailable in this environment")
    devices = [
        torch.cuda.get_device_properties(index)
        for index in range(torch.cuda.device_count())
    ]
    index = next(
        (
            i
            for i, properties in enumerate(devices)
            if "9070 XT" in properties.name.upper()
        ),
        None,
    )
    if index is None:
        index = next(
            (
                i
                for i, p in enumerate(devices)
                if getattr(p, "gcnArchName", "").split(":")[0] == "gfx1201"
            ),
            0,
        )
    return torch.device(f"cuda:{index}")


def select_device(name):
    """Select only the explicitly requested PyTorch backend; never fall back."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "rocm":
        return rocm_device()
    if name == "cuda":
        if not torch.version.cuda or not torch.cuda.is_available():
            raise SystemExit(
                "PyTorch NVIDIA CUDA backend unavailable in this environment"
            )
        return torch.device("cuda:0")
    raise ValueError(f"Unsupported device {name!r}; choose cpu, cuda, or rocm")


def verify(label, actual, expected, *, device):
    metrics = compare_logits(actual, expected)
    print(f"{label}: {metrics}")
    max_error, mean_error = (2e-5, 2e-6) if device.type == "cpu" else (5e-4, 5e-5)
    if (
        metrics.max_absolute_error > max_error
        or metrics.mean_absolute_error > mean_error
        or metrics.argmax_agreement != 1.0
    ):
        raise SystemExit(f"{label}: verification failed")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def verify_sessions(model, session, residual_info, lora_info, *, device):
    base = ROOT / "bmte_foundation"
    lora = ROOT / "bmte_lora_v1"
    fixture = load_file(base / "reference_logits.safetensors")
    tokens = fixture["tokens"].to(device)
    long_tokens = fixture["tokens_long"].to(device)
    dense = InferenceSession(model)
    other = InferenceSession(model, tokenizer_path=base / "tokenizers.json")
    other_info = other.load_adapter(lora / "module.json")
    other.activate_adapter(other_info.name)
    lora_fixture = load_file(lora / "reference_logits.safetensors")
    verify(
        "interleaved foundation",
        dense.prefill(tokens),
        fixture["logits"],
        device=device,
    )
    verify(
        "interleaved LoRA",
        other.prefill(tokens),
        lora_fixture["enabled"],
        device=device,
    )
    for bundle, name in (
        (ROOT / "bmte_residual_v1", residual_info.name),
        (lora, lora_info.name),
        (ROOT / "bmte_residual_v1", residual_info.name),
    ):
        session.activate_adapter(name)
        require(
            session.state.cache_state is CacheState.INVALIDATED,
            "Switch did not invalidate cache",
        )
        try:
            session.decode(tokens[:, :1])
        except RuntimeError as error:
            require("Prefill" in str(error), str(error))
        else:
            raise SystemExit("Switch allowed stale decode")
        expected = load_file(bundle / "reference_logits.safetensors")["enabled"]
        verify(
            f"{name} after switch and prefill",
            session.prefill(tokens),
            expected,
            device=device,
        )
        require(
            dense.cached_length == other.cached_length == tokens.size(1),
            "Switch changed a peer cache",
        )
    other.reset()
    require(
        session.cached_length == dense.cached_length == tokens.size(1),
        "Reset changed a peer cache",
    )
    other.prefill(tokens)
    dense.close()
    require(
        session.cached_length == other.cached_length == tokens.size(1),
        "Close changed a peer cache",
    )
    other.close()

    full = session.prefill(long_tokens)
    require(session.cached_length == 96, "Full-context prefill failed")
    try:
        session.decode(long_tokens[:, :1])
    except ValueError as error:
        require(
            "max_seq_len" in str(error) and session.cached_length == 96,
            "Unexpected boundary state",
        )
    else:
        raise SystemExit("Decode exceeded the 96-token context")
    session.reset()
    session.prefill(long_tokens[:, :-1])
    last = session.decode(long_tokens[:, -1:])
    verify("context boundary cached vs full prefix", last, full[:, -1:], device=device)
    session.close()
    require(session.state.cache_state is CacheState.CLOSED, "Session did not close")
    print("Interleaved switching, context boundary, and session cleanup passed")


def verify_greedy_validation(session, tokens):
    """Exercise public rejection on the selected device and compare greedy APIs."""
    prefix = tokens[:, :2]
    logits = session.prefill(prefix)
    expected = [prefix]
    for _ in range(3):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        expected.append(token)
        logits = session.decode(token)
    generated = session.generate(prefix, 3)
    require(torch.equal(generated, torch.cat(expected, dim=1)), "Greedy token mismatch")
    ready = session.state
    for invalid in (-1, session.metadata.config.vocab_size):
        external = torch.full_like(prefix[:, :1], invalid)
        for operation in (session.prefill, session.decode):
            try:
                operation(external)
            except ValueError as error:
                require("Token IDs" in str(error), str(error))
            else:
                raise SystemExit("Public API accepted an invalid external token")
            require(session.state == ready, "Invalid external token changed the cache")
    print("Validated public and internal greedy generation agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu", action="store_true", help="exercise the harness without ROCm"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "rocm"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.cpu and args.device:
        parser.error("--cpu and --device cannot be used together")
    device = select_device(args.device or ("cpu" if args.cpu else "rocm"))
    base = ROOT / "bmte_foundation"
    model = load_foundation(base / "control-5901.safetensors", device=device)
    fingerprint = state_fingerprint(model.state_dict())
    session = InferenceSession(model, tokenizer_path=base / "tokenizers.json")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"PyTorch {torch.__version__}, HIP {torch.version.hip}, {device} {device_name}, {session.metadata.dtype}"
    )
    fixture = load_file(base / "reference_logits.safetensors")
    baseline = session.forward(fixture["tokens"].to(device))
    verify("foundation vs training CPU", baseline, fixture["logits"], device=device)
    verify_greedy_validation(session, fixture["tokens"].to(device))
    residual = ROOT / "bmte_residual_v1"
    lora = ROOT / "bmte_lora_v1"
    provenance = json.loads((residual / "provenance.json").read_text())
    residual_info = session.load_adapter(
        "residual",
        residual / "module-7303-descending-40.safetensors",
        expected_tokenizer_sha256=provenance["tokenizer_sha256"],
    )
    lora_info = session.load_adapter(lora / "module.json")
    for bundle, info in ((residual, residual_info), (lora, lora_info)):
        print(f"{info.kind}: {info.checkpoint_sha256}")
        session.activate_adapter(info.name)
        fixture = load_file(bundle / "reference_logits.safetensors")
        tokens = fixture["tokens"].to(device)
        full = session.forward(tokens)
        verify("enabled vs training CPU", full, fixture["enabled"], device=device)
        scores = [session.prefill(tokens[:, :1])]
        for index in range(1, tokens.size(1)):
            scores.append(session.decode(tokens[:, index : index + 1]))
        verify("cached vs full prefix", torch.cat(scores, dim=1), full, device=device)
        verify_greedy_validation(session, tokens)
        session.deactivate_adapter()
        if session.cached_length or not torch.equal(session.forward(tokens), baseline):
            raise SystemExit(
                "Deactivation failed to restore the foundation or clear the cache"
            )
        session.detach_adapter()
        if not torch.equal(session.forward(tokens), baseline):
            raise SystemExit("Detachment failed to restore the foundation")

    verify_sessions(model, session, residual_info, lora_info, device=device)
    require(
        state_fingerprint(model.state_dict()) == fingerprint,
        "Shared foundation weights changed",
    )
    print("Frozen foundation fingerprint unchanged")


if __name__ == "__main__":
    main()
