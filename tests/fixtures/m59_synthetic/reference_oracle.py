"""Small independent functional oracle for deterministic test-only M59 fixtures."""

import torch
from torch.nn import functional as F


def _rotate(values, cosine, sine):
    even, odd = values[..., ::2], values[..., 1::2]
    return torch.stack(
        (even * cosine - odd * sine, odd * cosine + even * sine), -1
    ).flatten(-2)


def _projection(state, name, inputs, adapter):
    result = F.linear(inputs, state[f"{name}.weight"])
    if (
        adapter is None
        or f"{name}.{'U' if adapter[0] == 'residual-swiglu' else 'A'}.weight"
        not in adapter[1]
    ):
        return result
    kind, tensors, scale = adapter
    if kind == "residual-swiglu":
        u = F.linear(inputs, tensors[f"{name}.U.weight"])
        v = F.linear(inputs, tensors[f"{name}.V.weight"])
        delta = F.linear(F.silu(u) * v, tensors[f"{name}.D.weight"])
    else:
        delta = scale * F.linear(
            F.linear(inputs, tensors[f"{name}.A.weight"]),
            tensors[f"{name}.B.weight"],
        )
    return result + delta


def forward(state, tokens, config, *, adapter=None):
    """Compute full-sequence logits without importing the IE model classes."""
    batch, length = tokens.shape
    head_dim = config.width // config.heads
    frequencies = 10000 ** (
        -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    )
    positions = torch.arange(length, dtype=torch.float32)
    angles = positions[:, None] * frequencies
    cosine, sine = angles.cos(), angles.sin()
    hidden = F.embedding(tokens, state["embedding.weight"])

    for layer in range(config.layers):
        prefix = f"blocks.{layer}"
        normalized = F.rms_norm(
            hidden, (config.width,), state[f"{prefix}.attention_norm.weight"], 1e-5
        )
        projected = []
        for projection in ("q_proj", "k_proj", "v_proj"):
            site = f"{prefix}.attention.{projection}"
            x = _projection(state, site, normalized, adapter)
            x = x.reshape(batch, length, config.heads, head_dim).transpose(1, 2)
            if projection != "v_proj":
                x = _rotate(x, cosine, sine).contiguous()
            projected.append(x)
        query, key, value = projected
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        joined = attended.transpose(1, 2).reshape(batch, length, config.width)
        hidden = hidden + _projection(
            state,
            f"{prefix}.attention.out_proj",
            joined,
            adapter,
        )
        normalized = F.rms_norm(
            hidden, (config.width,), state[f"{prefix}.ffn_norm.weight"], 1e-5
        )
        gate = F.linear(normalized, state[f"{prefix}.gate_proj.weight"])
        up = F.linear(normalized, state[f"{prefix}.up_proj.weight"])
        hidden = hidden + F.linear(
            F.silu(gate) * up, state[f"{prefix}.down_proj.weight"]
        )

    hidden = F.rms_norm(hidden, (config.width,), state["norm.weight"], 1e-5)
    return F.linear(hidden, state["embedding.weight"])
