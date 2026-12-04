"""Inference-only implementation of the upstream v1 residual branch."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class ResidualSwiGLU:
    u: Tensor
    v: Tensor
    d: Tensor

    def __call__(self, inputs: Tensor) -> Tensor:
        if (
            inputs.ndim == 0
            or inputs.shape[-1] != self.u.shape[1]
            or inputs.dtype != self.u.dtype
            or inputs.device != self.u.device
        ):
            raise ValueError(
                "Residual SwiGLU input must match the projection width, dtype, and device"
            )
        return F.linear(
            F.silu(F.linear(inputs, self.u)) * F.linear(inputs, self.v), self.d
        )

    def to(self, device):
        return ResidualSwiGLU(self.u.to(device), self.v.to(device), self.d.to(device))
