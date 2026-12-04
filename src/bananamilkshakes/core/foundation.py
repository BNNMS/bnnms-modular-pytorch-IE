"""Architecture-specific forward path for the M59 frozen decoder."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .variable_length import (
    make_variable_length_state,
    model_config_signature,
    pack_variable_length_states,
    prefix_visibility_mask,
    unpack_variable_length_cache,
    validate_adapter_mapping,
    validate_single_token_input,
)

ARCHITECTURE = "bnnms-decoder-v1"
LayerKV = tuple[Tensor, Tensor]
ATTENTION_ADAPTER_PROJECTIONS = ("q_proj", "v_proj", "out_proj")


def attachment_sites(config):
    return tuple(
        f"blocks.{index}.attention.{projection}"
        for index in range(config.layers)
        for projection in ATTENTION_ADAPTER_PROJECTIONS
    )


@dataclass(frozen=True)
class FoundationConfig:
    vocab_size: int = 467
    max_seq_len: int = 96
    width: int = 112
    heads: int = 4
    layers: int = 3
    hidden_width: int = 224

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in vars(self).values()):
            raise ValueError("Foundation dimensions must be positive integers")
        if self.width % (2 * self.heads):
            raise ValueError("Each attention head must have an even width")


def _rotate(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)


class _Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.q_proj = nn.Linear(config.width, config.width, bias=False)
        self.k_proj = nn.Linear(config.width, config.width, bias=False)
        self.v_proj = nn.Linear(config.width, config.width, bias=False)
        self.out_proj = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin, previous, branches, cached_mask):
        batch, time, width = x.shape
        q, k, v = (
            self._project(name, x, branches)
            .reshape(batch, time, self.heads, -1)
            .transpose(1, 2)
            for name in ("q_proj", "k_proj", "v_proj")
        )
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q = _rotate(q, cos, sin).contiguous()
        k = _rotate(k, cos, sin).contiguous()
        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
        # SDPA boolean masks use True for visible positions. The cached multi-token
        # mask is bottom-right aligned and already includes every prefix key.
        if cached_mask is not None:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=cached_mask, is_causal=False
            )
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, is_causal=previous is None
            )
        joined = attended.transpose(1, 2).reshape(batch, time, width)
        return self._project("out_proj", joined, branches), (k, v)

    def _project(self, name, inputs, branches):
        result = getattr(self, name)(inputs)
        if branches is None or name not in branches:
            return result
        residual = branches[name](inputs)
        if (
            residual.shape != result.shape
            or residual.dtype != result.dtype
            or residual.device != result.device
        ):
            raise ValueError(f"Invalid adapter output at {name}")
        return result + residual


class _Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.width, eps=1e-5)
        self.attention = _Attention(config)
        self.ffn_norm = nn.RMSNorm(config.width, eps=1e-5)
        self.gate_proj = nn.Linear(config.width, config.hidden_width, bias=False)
        self.up_proj = nn.Linear(config.width, config.hidden_width, bias=False)
        self.down_proj = nn.Linear(config.hidden_width, config.width, bias=False)

    def forward(self, x, cos, sin, previous, branches, cached_mask):
        attention, state = self.attention(
            self.attention_norm(x), cos, sin, previous, branches, cached_mask
        )
        x = x + attention
        h = self.ffn_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)), state


class TokenValidationError(ValueError):
    """A request rejected before the model accesses cached tensors for execution."""


class Foundation(nn.Module):
    architecture = ARCHITECTURE

    def __init__(self, config: FoundationConfig):
        super().__init__()
        self._config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.width, eps=1e-5)
        self.requires_grad_(False)
        self.eval()

    @property
    def config(self) -> FoundationConfig:
        return self._config

    def forward(self, tokens: Tensor) -> Tensor:
        return self.forward_with_kv(tokens)[0]

    def _validate_previous(self, previous):
        if (
            not isinstance(previous, (tuple, list))
            or len(previous) != self.config.layers
        ):
            raise TokenValidationError("Expected one cache entry per layer")
        expected_device = self.embedding.weight.device
        expected_dtype = self.embedding.weight.dtype
        expected_heads = self.config.heads
        expected_head_width = self.config.width // expected_heads
        batch_size = cached_length = None
        for layer_state in previous:
            if not isinstance(layer_state, (tuple, list)) or len(layer_state) != 2:
                raise TokenValidationError(
                    "Each cache layer must contain key and value"
                )
            key, value = layer_state
            if not isinstance(key, Tensor) or not isinstance(value, Tensor):
                raise TokenValidationError("Cache keys and values must be tensors")
            if key.ndim != 4 or value.shape != key.shape:
                raise TokenValidationError("Invalid key/value cache shape")
            batch, heads, length, head_width = key.shape
            if (
                not batch
                or not length
                or heads != expected_heads
                or head_width != expected_head_width
                or key.device != expected_device
                or value.device != expected_device
                or key.dtype != expected_dtype
                or value.dtype != expected_dtype
            ):
                raise TokenValidationError("Incompatible key/value cache metadata")
            if batch_size is None:
                batch_size, cached_length = batch, length
            elif batch != batch_size or length != cached_length:
                raise TokenValidationError(
                    "Inconsistent cache batch or sequence length"
                )
        return batch_size, cached_length

    def forward_with_kv_last(
        self,
        tokens: Tensor,
        previous: tuple[LayerKV, ...] | None = None,
        *,
        adapters=None,
    ) -> tuple[Tensor, tuple[LayerKV, ...]]:
        """Return final-position logits while retaining all suffix KV states."""
        return self.forward_with_kv(
            tokens, previous, adapters=adapters, last_logits_only=True
        )

    @torch.inference_mode()
    def _wrap_variable_length_cache(
        self,
        cache: tuple[LayerKV, ...],
        *,
        adapters=None,
    ):
        """Tag an unpadded batch-one cache for the opt-in variable-length path."""
        try:
            adapter_identity = validate_adapter_mapping(
                adapters, attachment_sites(self.config)
            )
        except (TypeError, ValueError) as error:
            raise TokenValidationError(str(error)) from error
        batch_size, _ = self._validate_previous(cache)
        if batch_size != 1:
            raise TokenValidationError(
                "A variable-length cache state must own exactly one batch member"
            )
        return make_variable_length_state(
            cache,
            architecture=self.architecture,
            config_signature=model_config_signature(self.architecture, self.config),
            adapter_signature=adapter_identity,
        )

    @torch.inference_mode()
    def _forward_variable_length_decode(
        self,
        tokens: Tensor,
        previous_states,
        prefix_lengths: Tensor,
        *,
        adapters=None,
        padding_value: float = 0.0,
    ):
        """Decode exactly one token per member using temporary right-padded KV.

        ``previous_states`` must contain unpadded states made by
        :meth:`_wrap_variable_length_cache` or returned by this method. The
        returned states are independently owned and unpadded.
        """
        try:
            batch_size = validate_single_token_input(
                tokens,
                reference=self.embedding.weight,
                vocab_size=self.config.vocab_size,
                model_name="foundation",
            )
            adapter_identity = validate_adapter_mapping(
                adapters, attachment_sites(self.config)
            )
            config_signature = model_config_signature(self.architecture, self.config)
            padded_previous, lengths, padded_width = pack_variable_length_states(
                previous_states,
                prefix_lengths,
                architecture=self.architecture,
                config_signature=config_signature,
                adapter_signature=adapter_identity,
                layers=self.config.layers,
                kv_heads=self.config.heads,
                head_dim=self.config.width // self.config.heads,
                max_seq_len=self.config.max_seq_len,
                device=self.embedding.weight.device,
                dtype=self.embedding.weight.dtype,
                padding_value=padding_value,
            )
        except (TypeError, ValueError) as error:
            raise TokenValidationError(str(error)) from error
        cached_batch, cached_width = self._validate_previous(padded_previous)
        if cached_batch != batch_size or cached_width != padded_width:
            raise TokenValidationError(
                "Variable-length cache batch layout is inconsistent"
            )

        head_width = self.config.width // self.config.heads
        frequencies = 10000 ** (
            -torch.arange(0, head_width, 2, device=tokens.device, dtype=torch.float32)
            / head_width
        )
        positions = torch.tensor(lengths, device=tokens.device, dtype=torch.float32)
        angles = positions[:, None] * frequencies[None, :]
        cos, sin = angles.cos()[:, None, None, :], angles.sin()[:, None, None, :]
        cached_mask = prefix_visibility_mask(
            lengths, padded_width, device=tokens.device
        )
        hidden = self.embedding(tokens)
        padded_cache = []
        for index, block in enumerate(self.blocks):
            branches = None
            if adapters is not None:
                branches = {
                    name: adapters[site]
                    for name in ATTENTION_ADAPTER_PROJECTIONS
                    if (site := f"blocks.{index}.attention.{name}") in adapters
                }
            hidden, layer_cache = block(
                hidden,
                cos,
                sin,
                padded_previous[index],
                branches,
                cached_mask,
            )
            padded_cache.append(layer_cache)
        logits = F.linear(self.norm(hidden), self.embedding.weight)
        try:
            states = unpack_variable_length_cache(
                tuple(padded_cache),
                lengths,
                padded_width,
                architecture=self.architecture,
                config_signature=config_signature,
                adapter_signature=adapter_identity,
            )
        except (TypeError, ValueError) as error:
            raise TokenValidationError(str(error)) from error
        return logits, states

    def forward_with_kv(
        self,
        tokens: Tensor,
        previous: tuple[LayerKV, ...] | None = None,
        *,
        adapters=None,
        last_logits_only: bool = False,
    ) -> tuple[Tensor, tuple[LayerKV, ...]]:
        if type(last_logits_only) is not bool:
            raise TokenValidationError("last_logits_only must be a boolean")
        if previous is not None:
            cached_batch, offset = self._validate_previous(previous)
        else:
            cached_batch, offset = None, 0
        if (
            not isinstance(tokens, Tensor)
            or tokens.ndim != 2
            or not tokens.size(0)
            or not 1 <= tokens.size(1) <= self.config.max_seq_len - offset
        ):
            raise TokenValidationError(
                "Expected nonempty [batch, sequence] tokens within max_seq_len"
            )
        if tokens.dtype != torch.long or tokens.device != self.embedding.weight.device:
            raise TokenValidationError("Tokens must be int64 on the foundation device")
        if previous is not None and tokens.size(0) != cached_batch:
            raise TokenValidationError(
                "Cached suffix batch size must match the previous cache"
            )
        if torch.is_autocast_enabled(tokens.device.type):
            raise TokenValidationError(
                "Autocast is unsupported for foundation inference"
            )
        if ((tokens < 0) | (tokens >= self.config.vocab_size)).any().item():
            raise TokenValidationError(
                "Token IDs must be within the foundation vocabulary"
            )

        head_width = self.config.width // self.config.heads
        frequencies = 10000 ** (
            -torch.arange(0, head_width, 2, device=tokens.device, dtype=torch.float32)
            / head_width
        )
        angles = (
            torch.arange(offset, offset + tokens.size(1), device=tokens.device)[:, None]
            * frequencies
        )
        cos, sin = angles.cos(), angles.sin()
        cached_mask = None
        if previous is not None and tokens.size(1) > 1:
            key_positions = torch.arange(offset + tokens.size(1), device=tokens.device)
            query_end_positions = offset + torch.arange(
                tokens.size(1), device=tokens.device
            )
            cached_mask = (
                key_positions.unsqueeze(0) <= query_end_positions.unsqueeze(1)
            )[None, None, :, :]
        x = self.embedding(tokens)
        cache = []
        for index, block in enumerate(self.blocks):
            branches = None
            if adapters is not None:
                branches = {
                    name: adapters[site]
                    for name in ATTENTION_ADAPTER_PROJECTIONS
                    if (site := f"blocks.{index}.attention.{name}") in adapters
                }
            x, state = block(
                x,
                cos,
                sin,
                None if previous is None else previous[index],
                branches,
                cached_mask,
            )
            cache.append(state)
        hidden = self.norm(x)
        if last_logits_only:
            hidden = hidden[:, -1:, :]
        return F.linear(hidden, self.embedding.weight), tuple(cache)
