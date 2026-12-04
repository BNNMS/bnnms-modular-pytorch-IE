"""Inference-only branch matching the upstream single-adapter LoRA v1 format."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class LoRA:
    a: Tensor
    b: Tensor
    scale: float

    def __call__(self, inputs: Tensor) -> Tensor:
        if (
            inputs.ndim == 0
            or inputs.shape[-1] != self.a.shape[1]
            or inputs.dtype != self.a.dtype
            or inputs.device != self.a.device
        ):
            raise ValueError(
                "LoRA input must match the projection width, dtype, and device"
            )
        return self.scale * F.linear(F.linear(inputs, self.a), self.b)

    def to(self, device):
        return LoRA(self.a.to(device), self.b.to(device), self.scale)
