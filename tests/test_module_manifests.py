import json
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from bananamilkshakes.core.foundation_checkpoint import load_foundation
from bananamilkshakes.modules.lora import LoRA
from bananamilkshakes.modules.module_manifest import resolve_weights
from bananamilkshakes.runtime.inference import InferenceSession
from bananamilkshakes.runtime.parity import compare_logits

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "tests" / "fixtures" / "m59_synthetic"
MODULE = BUNDLE / "synthetic-lora.json"
RESIDUAL = BUNDLE
FOUNDATION = BUNDLE
BASE = BUNDLE / "synthetic-foundation.safetensors"
FIXTURE = BUNDLE / "synthetic-lora-logits.safetensors"
TOKENS = torch.tensor([[0, 42, 137, 4]])


@pytest.mark.parametrize(
    "filename",
    [
        "C:/outside/weights.safetensors",
        "C:\\outside\\weights.safetensors",
        "\\\\server\\share\\weights.safetensors",
        "folder/../weights.safetensors",
        "folder\\..\\weights.safetensors",
    ],
)
def test_manifest_path_rejects_windows_roots_and_traversal(tmp_path, filename):
    with pytest.raises(ValueError):
        resolve_weights(tmp_path, filename)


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
    return model, InferenceSession(
        model, tokenizer_path=FOUNDATION / "synthetic-tokenizer.json"
    )


def copy_manifest(source, source_dir, target_dir):
    manifest = json.loads(source.read_text())
    weights = target_dir / manifest["weights"]["path"]
    weights.write_bytes((source_dir / weights.name).read_bytes())
    path = target_dir / "module.json"
    path.write_text(json.dumps(manifest))
    return manifest, path, weights


def test_lora_independent_parity_and_frozen_weights(engine):
    model, session = engine
    info = session.load_adapter(MODULE)
    assert info.name == info.module_id == "synthetic-lora"
    assert info.kind == "lora" and info.rank == info.alpha == 6
    assert info.sites == session.metadata.attachment_sites
    with safe_open(FIXTURE, framework="pt") as file:
        meta = file.metadata()
        assert meta["adapter_sha256"] == info.checkpoint_sha256
        assert meta["base_checkpoint_sha256"] == sha256(BASE.read_bytes()).hexdigest()
        assert (
            meta["reference_oracle_sha256"]
            == sha256((BUNDLE / "reference_oracle.py").read_bytes()).hexdigest()
        )
    fixture = load_file(FIXTURE)
    tokens = fixture["tokens"]
    assert torch.equal(session.forward(tokens), fixture["baseline"])
    session.attach_adapter(info.name)
    session.activate_adapter()
    for key, inputs in (("enabled", tokens), ("enabled_long", fixture["tokens_long"])):
        actual = session.forward(inputs)
        assert torch.equal(session.forward(inputs), actual)
        metrics = compare_logits(actual, fixture[key])
        assert metrics.max_absolute_error <= 2e-5
        assert metrics.mean_absolute_error <= 2e-6
        assert metrics.argmax_agreement == 1.0
    assert not torch.equal(session.forward(tokens), fixture["baseline"])
    session.deactivate_adapter()
    assert torch.equal(session.forward(tokens), fixture["disabled"])
    session.activate_adapter()
    session.detach_adapter()
    assert torch.equal(session.forward(tokens), fixture["detached"])
    assert torch.equal(session.forward(tokens), fixture["baseline"])
    for key, weight in load_file(BASE).items():
        assert torch.equal(
            model.state_dict()[key].view(torch.uint8), weight.view(torch.uint8)
        )
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_manifest_checkpoint_paths_with_spaces(engine, tmp_path):
    _, session = engine
    directory = tmp_path / "bundle with spaces"
    directory.mkdir()
    manifest = json.loads(MODULE.read_text())
    manifest["weights"]["path"] = "adapter weights.safetensors"
    (directory / manifest["weights"]["path"]).write_bytes(
        (BUNDLE / "synthetic-lora.safetensors").read_bytes()
    )
    path = directory / "module.json"
    path.write_text(json.dumps(manifest))
    assert session.load_adapter(path).name == manifest["module_id"]


def test_nonunit_lora_scale_and_orientation():
    branch = LoRA(torch.tensor([[2.0, 3.0]]), torch.tensor([[4.0], [-2.0]]), 0.25)
    assert torch.equal(branch(torch.tensor([[1.0, 2.0]])), torch.tensor([[8.0, -4.0]]))


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("schema_version", True, "schema_version"),
        ("module_version", 2, "module_version"),
        ("module_type", "named-lora", "module_type"),
        ("module_id", "../adapter", "module_id"),
        ("base_sha256", "0" * 64, "base fingerprint"),
        ("tokenizer_sha256", "0" * 64, "tokenizer fingerprint"),
        ("hook_contract_version", 2, "hook_contract_version"),
        ("dependencies", ["other"], "dependencies"),
        ("cache_policy", "reuse", "cache policy"),
        ("hyperparameters", {"rank": 6, "alpha": float("inf")}, "positive and finite"),
        ("hyperparameters", {"rank": 6, "alpha": 3}, "Embedded checkpoint metadata"),
        ("sites", [], "nonempty site"),
        (
            "sites",
            [{"id": "blocks.0.attention.k_proj", "input_dim": 112, "output_dim": 112}],
            "Unsupported adapter attachment site",
        ),
        ("unexpected", "extra", "module manifest fields"),
    ],
)
def test_manifest_rejections(engine, tmp_path, field, value, error):
    _, session = engine
    manifest, path, _ = copy_manifest(MODULE, BUNDLE, tmp_path)
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        session.load_adapter(path)
    assert session.list_adapters() == ()


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "traversal",
        "absolute",
        "symlink",
        "hash",
        "dimension",
        "parameter",
        "shape",
        "dtype",
        "keys",
    ],
)
def test_weight_validation(engine, tmp_path, case):
    _, session = engine
    directory = tmp_path / "bundle"
    directory.mkdir()
    manifest, path, weights = copy_manifest(MODULE, BUNDLE, directory)
    if case == "missing":
        weights.unlink()
    elif case in {"traversal", "absolute", "symlink"}:
        external = tmp_path / "external.safetensors"
        external.write_bytes(weights.read_bytes())
        if case == "symlink":
            weights.unlink()
            weights.symlink_to(external)
        else:
            manifest["weights"]["path"] = (
                f"../{external.name}" if case == "traversal" else str(external)
            )
    elif case == "hash":
        manifest["weights"]["sha256"] = "0" * 64
    elif case == "dimension":
        manifest["sites"][0]["input_dim"] = 111
    elif case == "parameter":
        key = next(iter(manifest["parameters"]))
        manifest["parameters"][key][0] = 1
    else:
        tensors = load_file(weights)
        key = next(iter(tensors))
        if case == "dtype":
            tensors[key] = tensors[key].half()
        elif case == "shape":
            tensors[key] = tensors[key][:1]
        else:
            tensors[f"extra.{key}"] = tensors.pop(key)
        save_file(tensors, weights)
        manifest["weights"]["sha256"] = sha256(weights.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(
        ValueError,
        match="path|missing|checksum|dimensions|manifest|shape or dtype|tensor keys",
    ):
        session.load_adapter(path)


def test_switching_isolation_cache_and_activation_failure(engine, tmp_path):
    model, session = engine
    _, path, _ = copy_manifest(
        RESIDUAL / "synthetic-residual.module.json", RESIDUAL, tmp_path
    )
    residual = session.load_adapter(path)
    lora = session.load_adapter(MODULE)
    other = InferenceSession(model)
    baseline = other.prefill(TOKENS)
    for info, fixture_path in (
        (residual, RESIDUAL / "synthetic-residual-logits.safetensors"),
        (lora, BUNDLE / "synthetic-lora-logits.safetensors"),
        (residual, RESIDUAL / "synthetic-residual-logits.safetensors"),
    ):
        session.activate_adapter(info.name)
        assert session.cached_length == 0 and other.cached_length == TOKENS.size(1)
        assert torch.equal(other.forward(TOKENS), baseline)
        with pytest.raises(RuntimeError, match="Prefill"):
            session.decode(TOKENS[:, :1])
        reference = load_file(fixture_path)
        result = session.prefill(reference["tokens"])
        torch.testing.assert_close(result, reference["enabled"], atol=2e-5, rtol=1e-5)
        before = session.list_adapters()
        with pytest.raises(KeyError):
            session.activate_adapter("uninstalled")
        assert session.list_adapters() == before
        assert session.cached_length == reference["tokens"].size(1)
        assert torch.equal(session.forward(reference["tokens"]), result)
    session.activate_adapter(lora.name)
    tokens = load_file(FIXTURE)["tokens_long"]
    expected = session.forward(tokens)
    scores = [session.prefill(tokens[:, :1])]
    for index in range(1, tokens.size(1)):
        scores.append(session.decode(tokens[:, index : index + 1]))
    actual = torch.cat(scores, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    assert compare_logits(actual, expected).argmax_agreement == 1.0
    session.deactivate_adapter()
    assert session.cached_length == 0
    assert torch.equal(session.prefill(TOKENS), baseline)
    session.activate_adapter(lora.name)
    session.prefill(TOKENS)
    session.detach_adapter()
    assert session.cached_length == 0
    expected = TOKENS
    for _ in range(3):
        token = other.forward(expected)[:, -1].argmax(dim=-1, keepdim=True)
        expected = torch.cat((expected, token), dim=1)
    assert torch.equal(session.generate(TOKENS, 3), expected)


def test_manifest_requires_actual_tokenizer(engine):
    model, _ = engine
    with pytest.raises(ValueError, match="tokenizer fingerprint"):
        InferenceSession(model).load_adapter(MODULE)


def test_switch_failure_during_device_preparation_leaves_active_adapter(
    engine, monkeypatch
):
    _, session = engine
    session.load_adapter("lora", MODULE)
    session.load_adapter("residual", RESIDUAL / "synthetic-residual.module.json")
    session.activate_adapter("residual")
    logits = session.prefill(TOKENS)
    status = session.list_adapters()
    original = LoRA.to
    attempts = []

    def fail_on_second_site(branch, device):
        attempts.append(device)
        if len(attempts) == 2:
            raise RuntimeError("Device transfer failed")
        return original(branch, device)

    monkeypatch.setattr(LoRA, "to", fail_on_second_site)
    with pytest.raises(RuntimeError, match="Device transfer failed"):
        session.activate_adapter("lora")
    assert len(attempts) == 2
    assert session.list_adapters() == status
    assert session.cached_length == TOKENS.size(1)
    assert torch.equal(session.forward(TOKENS), logits)
