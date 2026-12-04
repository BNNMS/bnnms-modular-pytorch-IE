"""Train one expansion against a tiny synthetic regression task."""

import torch
from torch.nn import functional as F

from ..modules.expansion import ExpansionModule
from ..runtime.manager import ModuleManager


def train_expansion(
    manager: ModuleManager, name: str, module: ExpansionModule, *, seed=0, steps=80
) -> tuple[float, float]:
    """Attach the expansion and return its initial and final training loss."""
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    base = manager.base
    manager.attach(name, module)
    manager.enable(name)
    base.freeze()
    module.requires_grad_(True)

    reference = base.input_projection.weight
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        inputs = torch.randn(32, base.input_dim, generator=generator).to(reference)
        hidden = base.encode(inputs)
        # A fixed nonlinear hidden-space edit defines the regression target.
        targets = base.decode(hidden + 0.5 * (hidden + 0.75).tanh())

    optimizer = torch.optim.Adam(module.parameters(), lr=0.03)
    initial_loss = F.mse_loss(base.decode(hidden + module(hidden)), targets).item()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(base.decode(hidden + module(hidden)), targets)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_loss = F.mse_loss(base.decode(hidden + module(hidden)), targets).item()
    optimizer.zero_grad(set_to_none=True)
    if not final_loss < initial_loss:
        raise RuntimeError("Synthetic training did not reduce loss")
    return initial_loss, final_loss
