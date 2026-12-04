"""Contract for independent residual expansions."""

from abc import ABC, abstractmethod

from torch import Tensor, nn

from .._checkpoint import positive_dimensions


class ResidualModule(nn.Module, ABC):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        positive_dimensions(input_dim=input_dim, output_dim=output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.enabled = True

    @abstractmethod
    def forward(self, hidden: Tensor) -> Tensor:
        """Return a residual with the same leading dimensions as hidden."""


def validate_name(name):
    if not isinstance(name, str) or not name or "." in name:
        raise ValueError("Module name must be a nonempty string without dots")
