"""The standalone residual base network."""

from contextlib import nullcontext

import torch
from torch import nn

from .._checkpoint import (
    FORMAT_VERSION,
    positive_dimensions,
    read_checkpoint,
    restore_state,
)


class BaseModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, *, seed=None):
        super().__init__()
        positive_dimensions(
            input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim
        )
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
            self.input_projection = nn.Linear(input_dim, hidden_dim, device="cpu")
            self.residual = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim, device="cpu"),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim, device="cpu"),
            )
            self.output_projection = nn.Linear(hidden_dim, output_dim, device="cpu")

    def encode(self, inputs):
        hidden = self.input_projection(inputs).tanh()
        return hidden + self.residual(hidden)

    def decode(self, hidden):
        return self.output_projection(hidden)

    def forward(self, inputs):
        return self.decode(self.encode(inputs))

    def freeze(self):
        self.requires_grad_(False)
        for parameter in self.parameters():
            parameter.grad = None

    def save_checkpoint(self, path):
        torch.save(
            {
                "format_version": FORMAT_VERSION,
                "kind": "base",
                "metadata": {
                    "input_dim": self.input_dim,
                    "hidden_dim": self.hidden_dim,
                    "output_dim": self.output_dim,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path):
        metadata, state = read_checkpoint(
            path, "base", {"input_dim", "hidden_dim", "output_dim"}
        )
        model = cls(**metadata, seed=0)
        restore_state(model, state)
        return model
