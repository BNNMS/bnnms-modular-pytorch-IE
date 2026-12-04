import json
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from bananamilkshakes.core.foundation import FoundationConfig
from bananamilkshakes.core.foundation_checkpoint import load_foundation
from bananamilkshakes.core.foundation_tokenizer import FoundationTokenizer
from bananamilkshakes.runtime.inference import InferenceSession
from bananamilkshakes.runtime.parity import compare_logits

BUNDLE = Path(__file__).resolve().parent / "fixtures" / "m59_synthetic"
CHECKPOINT = BUNDLE / "synthetic-foundation.safetensors"
LOGITS = BUNDLE / "synthetic-foundation-logits.safetensors"


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def session():
    return InferenceSession(load_foundation(CHECKPOINT))


@pytest.mark.parametrize("kwargs", [{"heads": 3}, {"layers": 0}, {"width": True}])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        FoundationConfig(**kwargs)


@pytest.mark.parametrize(
    "corruption",
    ["missing", "unexpected", "dtype", "shape", "config", "bool_config", "fingerprint"],
)
def test_checkpoint_rejection(tmp_path, corruption):
    with safe_open(CHECKPOINT, framework="pt", device="cpu") as file:
        metadata = json.loads(file.metadata()["checkpoint"])
        keys = file.keys()
        state = {key: file.get_tensor(key) for key in keys}
    if corruption == "missing":
        del state["norm.weight"]
    elif corruption == "unexpected":
        state["surplus"] = torch.ones(1)
    elif corruption == "dtype":
        state["norm.weight"] = state["norm.weight"].half()
    elif corruption == "shape":
        state["norm.weight"] = state["norm.weight"][:1]
    elif corruption == "config":
        metadata["config"]["max_seq_len"] = 95
    elif corruption == "bool_config":
        metadata["config"]["heads"] = True
    else:
        state["norm.weight"] = state["norm.weight"] + 1
    path = tmp_path / "invalid.safetensors"
    save_file(state, path, metadata={"checkpoint": json.dumps(metadata)})
    with pytest.raises(
        ValueError, match="tensors|shape or dtype|configuration|fingerprint"
    ):
        load_foundation(path)


def test_weights_frozen_and_unchanged():
    model = load_foundation(CHECKPOINT)
    session = InferenceSession(model)
    assert sum(p.numel() for p in model.parameters()) == 429_408
    assert len(model.state_dict()) == 29
    assert all(not p.requires_grad for p in model.parameters())
    session.generate(torch.tensor([[0, 107, 104]]), 4)

    expected = load_file(CHECKPOINT)
    for name, weight in model.state_dict().items():
        assert torch.equal(weight.view(torch.uint8), expected[name].view(torch.uint8))
    manifest = json.loads((BUNDLE / "provenance.json").read_text())
    assert (
        sha256(CHECKPOINT.read_bytes()).hexdigest()
        == manifest["artifacts"][CHECKPOINT.name]
    )


@pytest.mark.parametrize("suffix", ["", "_long"])
def test_deterministic_reference_parity(session, suffix):
    with safe_open(LOGITS, framework="pt", device="cpu") as file:
        assert (
            file.metadata()["base_checkpoint_sha256"]
            == sha256(CHECKPOINT.read_bytes()).hexdigest()
        )
        assert (
            file.metadata()["reference_oracle_sha256"]
            == sha256((BUNDLE / "reference_oracle.py").read_bytes()).hexdigest()
        )
        tokens, expected = (
            file.get_tensor(f"tokens{suffix}"),
            file.get_tensor(f"logits{suffix}"),
        )
    actual = session.forward(tokens)
    assert actual.dtype == torch.float32 and torch.equal(
        actual, session.forward(tokens)
    )
    metrics = compare_logits(actual, expected)
    assert metrics.max_absolute_error <= 2e-5
    assert metrics.mean_absolute_error <= 2e-6
    assert metrics.argmax_agreement == 1.0


def test_cache_matches_full_context_and_resets(session):
    tokens = load_file(LOGITS)["tokens"]
    logits = session.forward(tokens)
    assert session.cached_length == 0
    assert torch.equal(session.prefill(tokens[:, :3]), session.forward(tokens[:, :3]))
    for index in range(3, tokens.size(1)):
        cached = session.decode(tokens[:, index : index + 1])
        torch.testing.assert_close(
            cached, logits[:, index : index + 1], atol=2e-5, rtol=1e-5
        )
        assert session.cached_length == index + 1
    with pytest.raises(ValueError, match="one token"):
        session.decode(tokens[:, :2])
    assert session.cached_length == tokens.size(1)
    session.reset()
    assert session.cached_length == 0
    with pytest.raises(RuntimeError, match="Prefill"):
        session.decode(tokens[:, :1])
    assert torch.equal(session.prefill(tokens), logits)


def test_cache_reaches_context_boundary(session):
    tokens = load_file(LOGITS)["tokens_long"]
    expected = session.forward(tokens)
    scores = [session.prefill(tokens[:, :1])]
    scores.extend(
        session.decode(tokens[:, index : index + 1]) for index in range(1, 96)
    )
    actual = torch.cat(scores, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    assert compare_logits(actual, expected).argmax_agreement == 1.0
    assert session.cached_length == 96
    with pytest.raises(ValueError, match="max_seq_len"):
        session.decode(tokens[:, -1:])
    assert session.cached_length == 96


def test_greedy_generation(session):
    prompt = torch.tensor([[0, 107, 104], [0, 7, 29]])
    expected = prompt
    for _ in range(5):
        next_token = session.forward(expected)[:, -1].argmax(dim=-1, keepdim=True)
        expected = torch.cat((expected, next_token), dim=1)
    assert torch.equal(session.generate(prompt, 5), expected)
    assert session.cached_length == expected.size(1)
    assert torch.equal(session.generate(prompt, 0), prompt)


def test_metadata_and_cache_invalidation():
    model = load_foundation(CHECKPOINT)
    session = InferenceSession(model)
    metadata = session.metadata
    assert metadata.architecture == "bnnms-decoder-v1"
    assert metadata.config == FoundationConfig()
    assert metadata.dtype == torch.float32
    assert metadata.device == torch.device("cpu")
    assert len(metadata.attachment_sites) == 9
    assert len(set(metadata.attachment_sites)) == 9
    for layer in range(3):
        for name in ("q_proj", "v_proj", "out_proj"):
            site = f"blocks.{layer}.attention.{name}"
            assert site in metadata.attachment_sites
            assert isinstance(model.get_submodule(site), torch.nn.Linear)
    with pytest.raises(FrozenInstanceError):
        metadata.config.width = 42
    with pytest.raises(AttributeError):
        model.config = FoundationConfig()

    session.prefill(torch.tensor([[0, 4]]))
    model.double()
    assert session.cached_length == 0
    assert session.metadata.dtype == torch.float64


def test_foundation_tokenizer():
    tokenizer = FoundationTokenizer.load(BUNDLE / "synthetic-tokenizer.json")
    assert tokenizer.vocab_size == 467
    assert tokenizer.encode("he") == [259]
    assert tokenizer.encode("🙂") == [byte + 3 for byte in "🙂".encode()]
    text = "hello, world!\t café"
    assert tokenizer.decode([0, *tokenizer.encode(text), 1]) == text
