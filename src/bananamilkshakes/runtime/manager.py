"""Register expansions and compose their residuals."""

from torch import nn

from ..core.model import BaseModel
from ..modules.interface import ResidualModule, validate_name


class ModuleManager(nn.Module):
    def __init__(self, base: BaseModel):
        super().__init__()
        self.base = base
        self._expansions = nn.ModuleDict()

    def attach(self, name: str, module: ResidualModule):
        validate_name(name)
        key = f"expansion_{name}"
        if key in self._expansions:
            raise ValueError(f"Module name already attached: {name!r}")
        if not isinstance(module, ResidualModule):
            raise TypeError("Expected a ResidualModule")
        hidden_dim = self.base.hidden_dim
        if (module.input_dim, module.output_dim) != (hidden_dim, hidden_dim):
            raise ValueError(
                f"Module dimensions must both match base hidden_dim {hidden_dim}"
            )
        if any(module is attached for attached in self._expansions.values()):
            raise ValueError("Module instance is already attached")
        if set(module.parameters()).intersection(self.parameters()):
            raise ValueError(
                "Module parameters must be independent of registered parameters"
            )
        reference = self.base.input_projection.weight
        module.to(device=reference.device, dtype=reference.dtype)
        module.train(self.training)
        self._expansions[key] = module

    def detach(self, name: str) -> ResidualModule:
        return self._expansions.pop(f"expansion_{name}")

    def enable(self, name: str):
        self._expansions[f"expansion_{name}"].enabled = True

    def disable(self, name: str):
        self._expansions[f"expansion_{name}"].enabled = False

    def list_modules(self) -> dict[str, bool]:
        return {
            key.removeprefix("expansion_"): self._expansions[key].enabled
            for key in sorted(self._expansions)
        }

    def forward(self, inputs):
        hidden = self.base.encode(inputs)
        combined = hidden
        for key in sorted(self._expansions):
            module = self._expansions[key]
            if module.enabled:
                combined = combined + module(hidden)
        return self.base.decode(combined)
