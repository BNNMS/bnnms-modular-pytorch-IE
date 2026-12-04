"""Compare logits against externally produced reference tensors."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ParityMetrics:
    max_absolute_error: float
    mean_absolute_error: float
    max_relative_error: float | None
    argmax_agreement: float


def compare_logits(
    actual: Tensor, reference: Tensor, *, relative_floor: float = 0.01
) -> ParityMetrics:
    """Report relative error only for reference magnitudes at or above relative_floor."""
    if actual.shape != reference.shape or not actual.numel() or actual.ndim < 1:
        raise ValueError("Expected matching nonempty logits")
    if not relative_floor > 0:
        raise ValueError("relative_floor must be positive")
    actual = actual.detach().to(device="cpu", dtype=torch.float64)
    reference = reference.detach().to(device="cpu", dtype=torch.float64)
    if not (actual.isfinite().all() and reference.isfinite().all()):
        raise ValueError("Expected finite logits")
    error = (actual - reference).abs()
    magnitude = reference.abs()
    mask = magnitude >= relative_floor
    relative = (error[mask] / magnitude[mask]).max().item() if mask.any() else None
    agreement = (
        (actual.argmax(dim=-1) == reference.argmax(dim=-1)).double().mean().item()
    )
    return ParityMetrics(error.max().item(), error.mean().item(), relative, agreement)
