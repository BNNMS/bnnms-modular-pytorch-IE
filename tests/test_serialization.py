import pytest
import torch

from bananamilkshakes import BaseModel, ExpansionModule, ModuleManager, train_expansion


def test_separate_checkpoints_restore_trained_output(tmp_path):
    base = BaseModel(3, 6, 2, seed=1).double()
    manager = ModuleManager(base)
    expansion = ExpansionModule(6, 4, seed=3)
    train_expansion(manager, "trained", expansion, seed=4)
    inputs = torch.ones(2, 3, dtype=torch.float64)
    baseline, expected = base(inputs), manager(inputs)
    assert not torch.equal(baseline, expected)
    base_path, expansion_path = tmp_path / "base.pt", tmp_path / "trained.pt"

    base.save_checkpoint(base_path)
    expansion.save_checkpoint(expansion_path, name="trained")

    restored = ModuleManager(BaseModel.load_checkpoint(base_path))
    assert restored.list_modules() == {}
    assert torch.equal(restored(inputs), baseline)
    name, module = ExpansionModule.load_checkpoint(
        expansion_path, hidden_dim=restored.base.hidden_dim
    )
    assert name == "trained"
    assert module.up.weight.dtype == torch.float64
    restored.attach(name, module)
    assert torch.equal(restored(inputs), expected)
    with pytest.raises(ValueError, match="hidden_dim"):
        ExpansionModule.load_checkpoint(expansion_path, hidden_dim=7)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("name", "bad.name"),
        ("module_type", "unknown"),
        ("input_dim", 7),
        ("output_dim", 7),
        ("bottleneck_dim", 0),
        ("enabled", 1),
        ("format_version", 99),
    ],
)
def test_invalid_module_checkpoint_metadata(tmp_path, field, invalid):
    path = tmp_path / "expansion.pt"
    ExpansionModule(6, 3).save_checkpoint(path, name="test")
    payload = torch.load(path, weights_only=True)
    target = payload if field == "format_version" else payload["metadata"]
    target[field] = invalid
    torch.save(payload, path)
    with pytest.raises(ValueError):
        ExpansionModule.load_checkpoint(path, hidden_dim=6)


def test_base_checkpoint_rejects_unsupported_version(tmp_path):
    path = tmp_path / "base.pt"
    BaseModel(3, 6, 2).save_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload["format_version"] = 2
    torch.save(payload, path)
    with pytest.raises(ValueError, match="version"):
        BaseModel.load_checkpoint(path)
