import torch

from bananamilkshakes import BaseModel, ExpansionModule, ModuleManager, train_expansion


def parameter_bytes(module):
    return {
        name: bytes(value.detach().contiguous().view(torch.uint8).flatten().tolist())
        for name, value in module.named_parameters()
    }


def test_only_selected_expansion_learns():
    base = BaseModel(3, 6, 2, seed=1)
    manager = ModuleManager(base)
    unrelated = ExpansionModule(6, 2, seed=2)
    trained = ExpansionModule(6, 4, seed=3)
    with torch.no_grad():
        unrelated.up.weight.fill_(0.15)
    manager.attach("unrelated", unrelated)
    base_before = parameter_bytes(base)
    unrelated_before = parameter_bytes(unrelated)
    trained_before = parameter_bytes(trained)

    initial, final = train_expansion(manager, "trained", trained, seed=4)

    assert final < initial * 0.1
    assert manager.list_modules() == {"trained": True, "unrelated": True}
    assert all(
        not value.requires_grad and value.grad is None for value in base.parameters()
    )
    assert all(
        value.requires_grad and value.grad is None for value in unrelated.parameters()
    )
    assert parameter_bytes(base) == base_before
    assert parameter_bytes(unrelated) == unrelated_before
    assert parameter_bytes(trained) != trained_before
