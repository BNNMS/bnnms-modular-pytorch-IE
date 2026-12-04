import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from bananamilkshakes.core.foundation_checkpoint import load_foundation
from bananamilkshakes.runtime.inference import InferenceSession
from bananamilkshakes.runtime.parity import compare_logits

SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "m59_synthetic"
BASE = SNAPSHOT / "synthetic-foundation.safetensors"
TOKENIZER = SNAPSHOT / "synthetic-tokenizer.json"
ARTIFACT = SNAPSHOT / "synthetic-residual.safetensors"
FIXTURE = SNAPSHOT / "synthetic-residual-logits.safetensors"
PROVENANCE = json.loads((SNAPSHOT / "provenance.json").read_text())


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def engine():
    model = load_foundation(BASE)
    return model, InferenceSession(model, tokenizer_path=TOKENIZER)


def install(session, name="m80"):
    return session.load_adapter(
        name, ARTIFACT, expected_tokenizer_sha256=PROVENANCE["tokenizer_sha256"]
    )


def test_independent_reference_and_exact_restoration(engine):
    model, session = engine
    info = install(session)
    with safe_open(FIXTURE, framework="pt", device="cpu") as file:
        metadata = file.metadata()
        assert metadata["adapter_sha256"] == info.checkpoint_sha256
        assert (
            metadata["base_checkpoint_sha256"] == sha256(BASE.read_bytes()).hexdigest()
        )
        assert (
            metadata["reference_oracle_sha256"]
            == sha256((SNAPSHOT / "reference_oracle.py").read_bytes()).hexdigest()
        )
    assert info.kind == "residual-swiglu" and info.version == 1
    assert info.architecture == session.metadata.architecture
    assert info.checkpoint_sha256 == PROVENANCE["artifacts"][ARTIFACT.name]
    assert info.sites == session.metadata.attachment_sites
    assert info.hidden_width == 4
    assert sum(tensor.numel() for tensor in load_file(ARTIFACT).values()) == 12096

    fixture = load_file(FIXTURE)
    tokens = fixture["tokens"]
    baseline = session.forward(tokens)
    assert torch.equal(baseline, fixture["baseline"])
    assert not session.list_adapters()[0].attached
    session.attach_adapter("m80")
    assert session.list_adapters()[0].attached and not session.list_adapters()[0].active
    assert torch.equal(session.forward(tokens), baseline)
    session.activate_adapter()
    assert session.list_adapters()[0].active
    enabled = session.forward(tokens)
    assert not torch.equal(enabled, baseline)
    assert torch.equal(enabled, session.forward(tokens))
    for inputs, actual, expected in (
        (tokens, enabled, fixture["enabled"]),
        (
            fixture["tokens_long"],
            session.forward(fixture["tokens_long"]),
            fixture["enabled_long"],
        ),
    ):
        assert actual.shape[:2] == inputs.shape and actual.dtype == torch.float32
        metrics = compare_logits(actual, expected)
        assert metrics.max_absolute_error <= 2e-5
        assert metrics.mean_absolute_error <= 2e-6
        assert metrics.argmax_agreement == 1.0
    session.deactivate_adapter()
    assert torch.equal(session.forward(tokens), fixture["disabled"])
    session.activate_adapter()
    assert torch.equal(session.forward(tokens), enabled)
    session.detach_adapter()
    assert not session.list_adapters()[0].attached
    assert torch.equal(session.forward(tokens), fixture["detached"])
    assert torch.equal(session.forward(tokens), baseline)
    expected = load_file(BASE)
    assert model.state_dict().keys() == expected.keys()
    assert all(not p.requires_grad for p in model.parameters())
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("version", "manifest"),
        ("architecture", "manifest"),
        ("config", "configuration"),
        ("spec", "tensor manifest"),
        ("base", "base fingerprint"),
        ("tokenizer", "tokenizer fingerprint"),
        ("missing", "tensor keys"),
        ("extra", "tensor keys"),
        ("shape", "shape or dtype"),
        ("dtype", "shape or dtype"),
        ("site", "Unsupported"),
        ("duplicate", "Duplicate"),
    ],
)
def test_invalid_load_is_atomic(engine, tmp_path, change, message):
    _, session = engine
    install(session)
    session.attach_adapter("m80")
    session.activate_adapter()
    tokens = torch.tensor([[0, 44]])
    before = session.prefill(tokens)
    state = load_file(ARTIFACT)
    with safe_open(ARTIFACT, framework="pt", device="cpu") as file:
        info = json.loads(file.metadata()["checkpoint"])
    key = next(iter(state))
    if change == "version":
        info["version"] = True
    elif change == "architecture":
        info["architecture"] = "unknown"
    elif change == "config":
        info["config"]["width"] = 111
    elif change == "spec":
        info["tensors"] = {}
    elif change == "base":
        info["base_sha256"] = "0" * 64
    elif change == "tokenizer":
        info["tokenizer_sha256"] = "0" * 64
    elif change == "missing":
        del state[key]
    elif change == "extra":
        state["unexpected"] = torch.zeros(1)
    elif change == "shape":
        state[key] = state[key][:1]
    elif change == "dtype":
        state[key] = state[key].double()
    elif change == "site":
        info["targets"] = ["blocks.0.attention.k_proj"]
    else:
        info["targets"].append(info["targets"][0])
    path = tmp_path / "invalid.safetensors"
    save_file(state, path, metadata={"checkpoint": json.dumps(info)})
    with pytest.raises(ValueError, match=message):
        session.load_adapter("invalid", path)
    assert session.cached_length == 2
    assert len(session.list_adapters()) == 1 and session.list_adapters()[0].active
    assert torch.equal(session.forward(tokens), before)


def test_tokenizer_binding(engine, tmp_path):
    model, _ = engine
    fake = tmp_path / "different-tokenizer.json"
    fake.write_text("{}")
    for path in (None, fake):
        session = InferenceSession(model, tokenizer_path=path)
        with pytest.raises(ValueError, match="tokenizer fingerprint"):
            install(session)
        assert session.list_adapters() == ()


def test_cache_lifecycle_and_session_isolation(engine):
    model, session = engine
    other = InferenceSession(model)
    tokens = load_file(FIXTURE)["tokens_long"]
    baseline = other.prefill(tokens[:, :3])
    assert torch.equal(session.prefill(tokens[:, :3]), baseline)
    install(session)
    session.attach_adapter("m80")
    assert session.cached_length == 3
    session.activate_adapter()
    assert session.cached_length == 0 and other.cached_length == 3
    assert torch.equal(other.forward(tokens[:, :3]), baseline)
    with pytest.raises(RuntimeError, match="Prefill"):
        session.decode(tokens[:, 3:4])
    expected = session.forward(tokens)
    scores = [session.prefill(tokens[:, :1])]
    for index in range(1, tokens.size(1)):
        scores.append(session.decode(tokens[:, index : index + 1]))
    actual = torch.cat(scores, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    assert compare_logits(actual, expected).argmax_agreement == 1
    assert session.cached_length == 96
    session.deactivate_adapter()
    assert session.cached_length == 0
    assert torch.equal(session.prefill(tokens[:, :3]), baseline)
    session.activate_adapter()
    session.prefill(tokens[:, :3])
    session.detach_adapter()
    assert session.cached_length == 0
    with pytest.raises(RuntimeError, match="Prefill"):
        session.decode(tokens[:, 3:4])
    assert torch.equal(session.forward(tokens[:, :3]), baseline)


def test_failed_attachment_is_atomic(engine):
    model, session = engine
    install(session)
    with torch.no_grad():
        model.norm.weight.add_(1)
    tokens = torch.tensor([[0, 4]])
    baseline = session.prefill(tokens)
    with pytest.raises(ValueError, match="base fingerprint"):
        session.attach_adapter("m80")
    assert session.cached_length == 2
    assert not session.list_adapters()[0].attached
    assert torch.equal(session.forward(tokens), baseline)


def test_configuration_changes_rejected_during_forward(engine):
    model, session = engine
    install(session)
    session.attach_adapter("m80")
    entered, release = Event(), Event()

    def hold_forward(*_):
        entered.set()
        assert release.wait(5)

    with (
        model.embedding.register_forward_pre_hook(hold_forward),
        ThreadPoolExecutor(1) as pool,
    ):
        result = pool.submit(session.forward, torch.tensor([[0, 4]]))
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError, match="busy"):
                session.activate_adapter()
            with pytest.raises(RuntimeError, match="busy"):
                session.detach_adapter()
        finally:
            release.set()
        result.result(timeout=5)
    assert session.list_adapters()[0].attached and not session.list_adapters()[0].active
