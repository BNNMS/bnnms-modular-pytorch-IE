import json
from hashlib import sha256

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from test_qwen3_modules import tiny_model, write_module

from bananamilkshakes.core.qwen3 import (
    canonical_qwen3_json,
    portable_qwen3_foundation_identity,
    qwen3_dense_fingerprint,
    qwen3_portable_identity_fingerprint,
)
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


def _bundle(path, *, config=None, weight=b"weights", tokenizer=b"tokenizer"):
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps(
            config or {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
        ),
        encoding="utf-8",
    )
    (path / "model.safetensors").write_bytes(weight)
    (path / "tokenizer.json").write_bytes(tokenizer)
    (path / "tokenizer_config.json").write_bytes(b"tokenizer config")


def _portable_model():
    model = tiny_model()
    identity = {
        "format": 1,
        "architecture": "transformers-qwen3",
        "model_type": "qwen3",
        "config": {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"},
        "config_sha256": "1" * 64,
        "weight_files": [{"name": "model.safetensors", "sha256": "2" * 64}],
        "tokenizer_assets": [{"name": "tokenizer.json", "sha256": "3" * 64}],
        "dense_fingerprint": model._bnnms_foundation_fingerprint,
    }
    model._bnnms_portable_foundation_identity = identity
    model._bnnms_portable_foundation_identity_fingerprint = (
        qwen3_portable_identity_fingerprint(identity)
    )
    return model


def _write_v3(path, model, module_id, *, parent=None, seed=11):
    legacy_path, fingerprint = write_module(
        path.with_name(path.stem + "-legacy.safetensors"),
        model,
        module_id,
        fmt=2,
        parents=(() if parent is None else (parent,)),
        seed=seed,
    )
    with safe_open(legacy_path, framework="pt", device="cpu") as sf:
        info = json.loads(sf.metadata()["checkpoint"])
        names = tuple(sf.keys())
        state = {name: sf.get_tensor(name) for name in names}
    info["format"] = 3
    info["foundation"] = model._bnnms_portable_foundation_identity
    info["foundation_identity_fingerprint"] = (
        model._bnnms_portable_foundation_identity_fingerprint
    )
    save_file(state, path, metadata={"checkpoint": json.dumps(info)})
    legacy_path.unlink()
    return path, fingerprint


def test_training_canonical_json_reference_vector():
    payload = canonical_qwen3_json({"b": 1, "a": "é"})
    assert payload == b'{"a":"\xc3\xa9","b":1}'
    assert sha256(payload).hexdigest() == (
        "aa58fba8483623bed37c1b02edfccbdd9a53123837c20bfa4cb4049993a2872e"
    )


def test_portable_identity_matches_training_artifact_and_ignores_path(tmp_path):
    first, second = tmp_path / "one" / "model", tmp_path / "two" / "model"
    _bundle(first)
    _bundle(second)
    left = portable_qwen3_foundation_identity(first, "a" * 64)
    right = portable_qwen3_foundation_identity(second, "a" * 64)
    assert left == right
    assert "path" not in left
    assert qwen3_portable_identity_fingerprint(left) == (
        qwen3_portable_identity_fingerprint(right)
    )
    (first / "module.safetensors").write_bytes(b"unrelated module")
    assert portable_qwen3_foundation_identity(first, "a" * 64) == left


@pytest.mark.parametrize(
    "change",
    [
        lambda path: (path / "config.json").write_text(
            '{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":1}',
            encoding="utf-8",
        ),
        lambda path: (path / "model.safetensors").write_bytes(b"changed weights"),
        lambda path: (path / "tokenizer.json").write_bytes(b"changed tokenizer"),
        lambda path: (path / "tokenizer_config.json").write_bytes(b"changed config"),
    ],
)
def test_changed_portable_foundation_content_changes_identity(change, tmp_path):
    root = tmp_path / "model"
    _bundle(root)
    before = portable_qwen3_foundation_identity(root, "a" * 64)
    change(root)
    after = portable_qwen3_foundation_identity(root, "a" * 64)
    assert qwen3_portable_identity_fingerprint(before) != (
        qwen3_portable_identity_fingerprint(after)
    )


def test_dense_fingerprint_changes_portable_identity(tmp_path):
    root = tmp_path / "model"
    _bundle(root)
    first = portable_qwen3_foundation_identity(root, "a" * 64)
    second = portable_qwen3_foundation_identity(root, "b" * 64)
    assert qwen3_portable_identity_fingerprint(first) != (
        qwen3_portable_identity_fingerprint(second)
    )


def test_format3_loads_and_preserves_legacy_mixed_dependency_composition(tmp_path):
    model = _portable_model()
    session = Qwen3InferenceSession(model)
    legacy_path, parent_fp = write_module(
        tmp_path / "assistant.safetensors", model, "assistant", fmt=1
    )
    session.load_module(legacy_path, module_id="assistant")
    child_path, child_fp = _write_v3(
        tmp_path / "math.safetensors",
        model,
        "math",
        parent={"module_id": "assistant", "fingerprint": parent_fp},
    )
    child = session.load_module(child_path)
    assert child.format == 3
    assert child.fingerprint == child_fp
    assert child.parents == (("assistant", parent_fp),)
    session.replace_active_modules(("assistant", "math"))
    tokens = torch.tensor([[1, 2, 3]])
    before = qwen3_dense_fingerprint(model)
    logits = session.forward(tokens)
    assert logits.shape[0] == 1
    assert qwen3_dense_fingerprint(model) == before
    session.close()


def test_format2_remains_bound_to_legacy_foundation_path(tmp_path):
    source = _portable_model()
    checkpoint, _ = write_module(
        tmp_path / "legacy-v2.safetensors", source, "assistant", fmt=2
    )
    relocated = _portable_model()
    relocated._bnnms_foundation_identity = {
        **relocated._bnnms_foundation_identity,
        "path": "/relocated/qwen3",
    }
    session = Qwen3InferenceSession(relocated)
    with pytest.raises(ValueError, match="Incompatible Qwen foundation identity"):
        session.load_module(checkpoint)
    assert session.list_loaded_modules() == ()
    session.close()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("format", 4, "Unsupported Qwen module format"),
        ("kind", "lora", "format-3"),
        ("module_id", "bad.id", "identifier"),
        ("foundation_identity_fingerprint", "0" * 64, "portable Qwen foundation"),
    ],
)
def test_format3_rejects_bad_metadata(field, value, message, tmp_path):
    model = _portable_model()
    path, _ = _write_v3(tmp_path / "module.safetensors", model, "assistant")
    with safe_open(path, framework="pt", device="cpu") as sf:
        info = json.loads(sf.metadata()["checkpoint"])
        names = tuple(sf.keys())
        state = {name: sf.get_tensor(name) for name in names}
    info[field] = value
    bad = tmp_path / "bad.safetensors"
    save_file(state, bad, metadata={"checkpoint": json.dumps(info)})
    session = Qwen3InferenceSession(model)
    with pytest.raises(ValueError, match=message):
        session.load_module(bad)
    assert session.list_loaded_modules() == ()
    session.close()


def test_format3_rejects_extra_schema_field_and_missing_or_wrong_parent(tmp_path):
    model = _portable_model()
    _parent, parent_fp = write_module(
        tmp_path / "assistant.safetensors", model, "assistant", fmt=1
    )
    child, _ = _write_v3(
        tmp_path / "math.safetensors",
        model,
        "math",
        parent={"module_id": "assistant", "fingerprint": parent_fp},
    )
    with safe_open(child, framework="pt", device="cpu") as sf:
        info = json.loads(sf.metadata()["checkpoint"])
        names = tuple(sf.keys())
        state = {name: sf.get_tensor(name) for name in names}

    session = Qwen3InferenceSession(_portable_model())
    with pytest.raises(ValueError, match="Missing or incompatible"):
        session.load_module(child)
    wrong_parent = write_module(
        tmp_path / "wrong-parent.safetensors",
        session._model,
        "assistant",
        fmt=1,
        seed=99,
    )[1]
    wrong_parent_path, _ = write_module(
        tmp_path / "wrong-parent-loaded.safetensors",
        session._model,
        "assistant",
        fmt=1,
        seed=99,
    )
    session.load_module(wrong_parent_path, module_id="assistant")
    assert wrong_parent != parent_fp
    with pytest.raises(ValueError, match="Missing or incompatible"):
        session.load_module(child)

    info["unexpected"] = True
    malformed = tmp_path / "extra-field.safetensors"
    save_file(state, malformed, metadata={"checkpoint": json.dumps(info)})
    fresh = Qwen3InferenceSession(_portable_model())
    with pytest.raises(ValueError, match="format-3"):
        fresh.load_module(malformed)
    fresh.close()
    session.close()
