import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from bananamilkshakes.core.qwen3 import (
    ARCHITECTURE,
    identify_qwen3_foundation,
    qwen3_state_fingerprint,
    qwen3_tensor_spec,
)
from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession

SITE = "model.layers.0.mlp.down_proj"


def tiny_model(seed=2):
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    model.requires_grad_(False)
    model._bnnms_foundation_identity = {
        "architecture": ARCHITECTURE,
        "model_type": "qwen3",
        "path": "/synthetic/qwen3",
    }
    model._bnnms_foundation_fingerprint = qwen3_state_fingerprint(model.state_dict())
    return model


def write_module(
    path, model, module_id, *, fmt=1, parents=(), targets=(SITE,), seed=11
):
    torch.manual_seed(seed)
    width = 3
    state = {}
    sites = {}
    for site in targets:
        base = model.get_submodule(site)
        if hasattr(base, "base"):
            base = base.base
        sites[site] = {
            "in_features": base.in_features,
            "out_features": base.out_features,
            "base_dtype": str(base.weight.dtype),
        }
        state[f"{site}.U.weight"] = torch.randn(width, base.in_features)
        state[f"{site}.V.weight"] = torch.randn(width, base.in_features)
        state[f"{site}.D.weight"] = torch.randn(base.out_features, width)
    config = {
        "targets": list(targets),
        "hidden_width": width,
        "dtype": "torch.float32",
        "sites": sites,
    }
    info = {
        "format": fmt,
        "kind": "residual-swiglu" if fmt == 1 else "residual-swiglu-named",
        "architecture": ARCHITECTURE,
        "foundation": model._bnnms_foundation_identity,
        "foundation_fingerprint": model._bnnms_foundation_fingerprint,
        "module_config": config,
        "tensors": qwen3_tensor_spec(state),
    }
    if fmt == 2:
        info.update(module_id=module_id, parents=[dict(parent) for parent in parents])
    save_file(state, path, metadata={"checkpoint": json.dumps(info)})
    return path, qwen3_state_fingerprint(state)


def test_local_identity_hashes_expected_artifacts_and_is_path_sensitive(tmp_path):
    model_dir = tmp_path / "foundation"
    model_dir.mkdir()
    config = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
    (model_dir / "config.json").write_text(json.dumps(config))
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        (model_dir / name).write_bytes(name.encode())
    identity = identify_qwen3_foundation(model_dir)
    assert identity["path"] == str(model_dir.resolve())
    assert set(identity["files"]) == {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    assert identify_qwen3_foundation(model_dir) == identity
    with pytest.raises(ValueError, match="Qwen3ForCausalLM"):
        bad = tmp_path / "bad"
        bad.mkdir()
        (bad / "config.json").write_text('{"model_type":"qwen2"}')
        identify_qwen3_foundation(bad)


def test_foundation_fingerprint_is_stable_and_tensor_name_sensitive():
    state = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    assert qwen3_state_fingerprint(state) == qwen3_state_fingerprint(
        dict(reversed(list(state.items())))
    )
    assert qwen3_state_fingerprint(state) != qwen3_state_fingerprint(
        {"a": state["b"], "b": state["a"]}
    )


def test_legacy_and_named_residual_checkpoints_load_with_exact_specs(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    path, assistant_fp = write_module(
        tmp_path / "assistant.safetensors", model, "assistant"
    )
    status = session.load_module(path, module_id="assistant")
    assert status.format == 1
    assert status.fingerprint == assistant_fp
    assert status.parameter_count == 12 * 3 * 2 + 8 * 3
    assert status.tensor_payload_bytes == status.parameter_count * 4
    assert status.dtype is torch.float32 and status.device.type == "cpu"

    child_path, _ = write_module(
        tmp_path / "math.safetensors",
        model,
        "math",
        fmt=2,
        parents=({"module_id": "assistant", "fingerprint": assistant_fp},),
    )
    child = session.load_module(child_path)
    assert child.module_id == "math" and child.parents == (("assistant", assistant_fp),)
    assert [row.module_id for row in session.list_loaded_modules()] == [
        "assistant",
        "math",
    ]
    assert session.active_modules == ()
    assert session.loaded_parameter_bytes == 2 * status.tensor_payload_bytes
    assert session.active_parameter_bytes == 0
    session.close()


@pytest.mark.parametrize("corruption", ["shape", "dtype", "name", "kind", "identity"])
def test_invalid_checkpoint_records_are_rejected_without_loading(tmp_path, corruption):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    path, _ = write_module(tmp_path / "module.safetensors", model, "assistant")
    with safe_open(path, framework="pt", device="cpu") as sf:
        info = json.loads(sf.metadata()["checkpoint"])
        state = {name: sf.get_tensor(name) for name in sf.keys()}  # noqa: SIM118
    if corruption == "shape":
        state[f"{SITE}.U.weight"] = state[f"{SITE}.U.weight"][:, :-1]
        info["tensors"] = qwen3_tensor_spec(state)
    elif corruption == "dtype":
        state[f"{SITE}.U.weight"] = state[f"{SITE}.U.weight"].half()
        info["tensors"] = qwen3_tensor_spec(state)
    elif corruption == "name":
        state[f"{SITE}.U.weight.extra"] = state.pop(f"{SITE}.U.weight")
        info["tensors"] = qwen3_tensor_spec(state)
    elif corruption == "kind":
        info["kind"] = "lora"
    else:
        info["foundation"] = {**info["foundation"], "path": "/wrong/path"}
    corrupt_path = tmp_path / "corrupt.safetensors"
    save_file(
        {name: tensor.contiguous() for name, tensor in state.items()},
        corrupt_path,
        metadata={"checkpoint": json.dumps(info)},
    )
    before = session.composition_revision
    with pytest.raises(ValueError):
        session.load_module(corrupt_path, module_id="assistant")
    assert session.list_loaded_modules() == ()
    assert session.composition_revision == before
    session.close()


def test_unsupported_format_and_invalid_legacy_id_are_rejected(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    path, _ = write_module(tmp_path / "module.safetensors", model, "assistant")
    with pytest.raises(ValueError, match="runtime module ID"):
        session.load_module(path)
    with pytest.raises(ValueError, match="identifier"):
        session.load_module(path, module_id="bad.module")
    session.close()


def test_non_integer_checkpoint_format_is_rejected(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    path, _ = write_module(tmp_path / "module.safetensors", model, "assistant")
    with safe_open(path, framework="pt", device="cpu") as sf:
        info = json.loads(sf.metadata()["checkpoint"])
        state = {name: sf.get_tensor(name) for name in sf.keys()}  # noqa: SIM118
    info["format"] = True
    malformed = tmp_path / "malformed.safetensors"
    save_file(state, malformed, metadata={"checkpoint": json.dumps(info)})
    with pytest.raises(ValueError, match="Unsupported Qwen module format"):
        session.load_module(malformed, module_id="assistant")
    assert session.list_loaded_modules() == ()
    session.close()


def test_named_parent_requires_exact_loaded_fingerprint(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    child_path, _ = write_module(
        tmp_path / "child.safetensors",
        model,
        "math",
        fmt=2,
        parents=({"module_id": "assistant", "fingerprint": "0" * 64},),
    )
    with pytest.raises(ValueError, match="Missing or incompatible"):
        session.load_module(child_path)
    good_path, parent_fp = write_module(
        tmp_path / "parent.safetensors", model, "assistant"
    )
    session.load_module(good_path, module_id="assistant")
    with pytest.raises(ValueError, match="Missing or incompatible"):
        session.load_module(child_path)
    proper_path, _ = write_module(
        tmp_path / "proper-child.safetensors",
        model,
        "math",
        fmt=2,
        parents=({"module_id": "assistant", "fingerprint": parent_fp},),
    )
    session.load_module(proper_path)
    session.close()


def test_supported_site_set_follows_qwen_layers_and_rejects_other_projections(tmp_path):
    model = tiny_model()
    session = Qwen3InferenceSession(model)
    valid, _ = write_module(
        tmp_path / "layer1.safetensors",
        model,
        "layer1",
        fmt=2,
        targets=("model.layers.1.mlp.down_proj",),
    )
    session.load_module(valid)
    invalid, _ = write_module(
        tmp_path / "up.safetensors",
        model,
        "up",
        fmt=2,
        targets=("model.layers.0.mlp.up_proj",),
    )
    with pytest.raises(ValueError, match="Unsupported Qwen3 residual site"):
        session.load_module(invalid)
    assert [row.module_id for row in session.list_loaded_modules()] == ["layer1"]
    session.close()


def test_session_context_limit_can_only_reduce_native_limit():
    session = Qwen3InferenceSession(tiny_model(), context_size=16)
    assert session.context_limit == 16
    session.close()
    with pytest.raises(ValueError, match=r"native model limit \(32\)"):
        Qwen3InferenceSession(tiny_model(), context_size=33)
