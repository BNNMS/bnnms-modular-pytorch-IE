import pytest
import torch

from bananamilkshakes import BaseModel, ExpansionModule, ModuleManager


def test_seeded_base_inference():
    inputs = torch.ones(2, 3)
    rng = torch.random.get_rng_state()
    base = BaseModel(3, 5, 2, seed=5)
    same_base = BaseModel(3, 5, 2, seed=5)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert base(inputs).shape == (2, 2)
    assert torch.equal(base(inputs), same_base(inputs))
    assert torch.equal(base(inputs), base.decode(base.encode(inputs)))
    assert torch.equal(base(inputs), ModuleManager(base)(inputs))


def test_attachment_enable_disable_and_removal():
    manager = ModuleManager(BaseModel(3, 5, 2, seed=1))
    inputs = torch.ones(2, 3)
    baseline = manager(inputs)
    expansion = ExpansionModule(5, 2, seed=2)

    manager.attach("first", expansion)
    assert manager.list_modules() == {"first": True}
    assert torch.count_nonzero(expansion.up.weight) == 0
    assert torch.count_nonzero(expansion.up.bias) == 0
    assert torch.equal(manager(inputs), baseline)

    with torch.no_grad():
        expansion.up.bias.fill_(1)
    expanded = manager(inputs)
    assert not torch.equal(expanded, baseline)
    manager.disable("first")
    assert manager.list_modules() == {"first": False}
    assert torch.equal(manager(inputs), baseline)
    manager.enable("first")
    assert torch.equal(manager(inputs), expanded)
    assert manager.detach("first") is expansion
    assert manager.list_modules() == {}
    assert torch.equal(manager(inputs), baseline)
    assert set(manager.parameters()).isdisjoint(expansion.parameters())


def test_multiple_modules_share_base_representation_and_have_registered_parameters():
    base = BaseModel(3, 5, 2, seed=1)
    manager = ModuleManager(base)
    inputs = torch.ones(2, 3)
    a = ExpansionModule(5, 2, seed=2)
    b = ExpansionModule(5, 3, seed=3)
    with torch.no_grad():
        a.up.weight.fill_(0.7)
        b.up.weight.fill_(0.4)
    manager.attach("b", b)
    manager.attach("a", a)

    hidden = base.encode(inputs)
    expected = base.decode(hidden + a(hidden) + b(hidden))
    assert torch.equal(manager(inputs), expected)
    parameters = dict(manager.named_parameters())
    assert parameters["_expansions.expansion_a.down.weight"] is a.down.weight
    assert parameters["_expansions.expansion_b.down.weight"] is b.down.weight
    assert set(parameters.values()) == set(base.parameters()) | set(
        a.parameters()
    ) | set(b.parameters())
    manager.detach("b")
    manager.attach("b", b)
    assert torch.equal(manager(inputs), expected)


def test_attachment_rejects_incompatible_and_duplicate_modules():
    manager = ModuleManager(BaseModel(3, 5, 2, seed=1))
    with pytest.raises(ValueError, match="hidden_dim"):
        manager.attach("bad", ExpansionModule(4, 2))
    module = ExpansionModule(5, 2)
    manager.attach("first", module)
    with pytest.raises(ValueError, match="name already attached"):
        manager.attach("first", ExpansionModule(5, 2))
    with pytest.raises(ValueError, match="instance is already attached"):
        manager.attach("alias", module)
    assert manager.list_modules() == {"first": True}
