"""Detachable neural network expansions in PyTorch."""

from .core.model import BaseModel
from .modules.expansion import ExpansionModule
from .modules.interface import ResidualModule
from .runtime.manager import ModuleManager
from .training.trainer import train_expansion

__all__ = [
    "BaseModel",
    "ExpansionModule",
    "ModuleManager",
    "ResidualModule",
    "train_expansion",
]
