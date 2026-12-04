"""A bottleneck MLP with its own weights and checkpoint."""

from contextlib import nullcontext

import torch
from torch import nn

from .._checkpoint import (
    FORMAT_VERSION,
    positive_dimensions,
    read_checkpoint,
    restore_state,
)
from .interface import ResidualModule, validate_name


class ExpansionModule(ResidualModule):
    def __init__(self, hidden_dim: int, bottleneck_dim: int, *, seed=None):
        super().__init__(hidden_dim, hidden_dim)
        positive_dimensions(bottleneck_dim=bottleneck_dim)
        self.bottleneck_dim = bottleneck_dim
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
            self.down = nn.Linear(hidden_dim, bottleneck_dim, device="cpu")
            self.up = nn.Linear(bottleneck_dim, hidden_dim, device="cpu")
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        return self.up(self.down(hidden).tanh())

    def save_checkpoint(self, path, *, name):
        validate_name(name)
        torch.save(
            {
                "format_version": FORMAT_VERSION,
                "kind": "module",
                "metadata": {
                    "name": name,
                    "module_type": "bottleneck_mlp",
                    "input_dim": self.input_dim,
                    "output_dim": self.output_dim,
                    "bottleneck_dim": self.bottleneck_dim,
                    "enabled": self.enabled,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path, *, hidden_dim):
        metadata, state = read_checkpoint(
            path,
            "module",
            {
                "name",
                "module_type",
                "input_dim",
                "output_dim",
                "bottleneck_dim",
                "enabled",
            },
        )
        validate_name(metadata["name"])
        if (
            metadata["module_type"] != "bottleneck_mlp"
            or type(metadata["enabled"]) is not bool
        ):
            raise ValueError("Invalid module type or enabled state")
        positive_dimensions(
            hidden_dim=hidden_dim,
            input_dim=metadata["input_dim"],
            output_dim=metadata["output_dim"],
            bottleneck_dim=metadata["bottleneck_dim"],
        )
        if (metadata["input_dim"], metadata["output_dim"]) != (hidden_dim, hidden_dim):
            raise ValueError(
                f"Checkpoint module dimensions must both match base hidden_dim {hidden_dim}"
            )
        module = cls(hidden_dim, metadata["bottleneck_dim"], seed=0)
        restore_state(module, state)
        module.enabled = metadata["enabled"]
        return metadata["name"], module
