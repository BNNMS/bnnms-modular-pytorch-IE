"""CPU/PyTorch reference path for the pinned Microsoft BitNet checkpoint."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import RLock
from time import perf_counter

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .foundation import TokenValidationError
from .variable_length import (
    make_variable_length_state,
    model_config_signature,
    pack_variable_length_states,
    prefix_visibility_mask,
    unpack_variable_length_cache,
    validate_single_token_input,
)

ARCHITECTURE = "bitnet-b1.58-2B-4T"
HF_REVISION = "04c3b9ad9361b824064a1f25ea60a8be9599b127"
HF_WEIGHTS_SHA256 = "8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b"
HF_CONFIG_SHA256 = "2b43e80788972e6d53967b01ac3609d7df23cf0aabb0c866e51be694a59c1149"
HF_TOKENIZER_SHA256 = "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"
HF_TOKENIZER_CONFIG_SHA256 = (
    "d27b698683435b0b0dd544a591a30196b2b63f5fd4c8c64b9060a84dc185386f"
)
HF_SPECIAL_TOKENS_SHA256 = (
    "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc"
)
PACKED_VALUES = 4
_SHARED_ACTIVATION_QUANTIZATION = ContextVar(
    "bitnet_shared_activation_quantization", default=None
)


def _empty_hybrid_metrics():
    return {
        "gpu_model_preparation_seconds": 0.0,
        "gpu_model_storage_bytes": 0,
        "gpu_model_preparation_count": 0,
        "gpu_prefill_seconds": 0.0,
        "gpu_prefill_device_seconds": 0.0,
        "input_token_transfer_seconds": 0.0,
        "prefill_synchronization_seconds": 0.0,
        "kv_cache_transfer_seconds": 0.0,
        "prefill_logits_transfer_seconds": 0.0,
        "kv_cache_transfer_bytes": 0,
        "prefill_logits_transfer_bytes": 0,
        "input_token_transfer_bytes": 0,
        "gpu_kv_cache_bytes": 0,
        "gpu_kv_cache_layout": [],
        "cpu_kv_cache_bytes": 0,
        "cpu_kv_cache_layout": [],
        "gpu_peak_memory_allocated_bytes": 0,
    }


@dataclass(frozen=True)
class BitNetConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    hidden_act: str = "relu2"
    model_type: str = "bitnet"
    tie_word_embeddings: bool = True

    @property
    def layers(self):
        return self.num_hidden_layers

    @property
    def max_seq_len(self):
        return self.max_position_embeddings

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def read(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        quant = raw.get("quantization_config", {})
        if (
            raw.get("model_type") != "bitnet"
            or raw.get("architectures") != ["BitNetForCausalLM"]
            or raw.get("torch_dtype") != "bfloat16"
            or raw.get("tie_word_embeddings") is not True
            or quant
            != {
                "quant_method": "bitnet",
                "linear_class": "autobitlinear",
                "quantization_mode": "offline",
            }
        ):
            raise ValueError("Unsupported BitNet architecture or quantization format")
        try:
            config = cls(
                vocab_size=raw["vocab_size"],
                hidden_size=raw["hidden_size"],
                intermediate_size=raw["intermediate_size"],
                num_hidden_layers=raw["num_hidden_layers"],
                num_attention_heads=raw["num_attention_heads"],
                num_key_value_heads=raw["num_key_value_heads"],
                max_position_embeddings=raw["max_position_embeddings"],
                rms_norm_eps=raw["rms_norm_eps"],
                rope_theta=raw["rope_theta"],
                hidden_act=raw["hidden_act"],
                tie_word_embeddings=raw["tie_word_embeddings"],
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete BitNet configuration") from error
        dimensions = (
            config.vocab_size,
            config.hidden_size,
            config.intermediate_size,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.max_position_embeddings,
        )
        if (
            any(type(value) is not int or value <= 0 for value in dimensions)
            or config.hidden_size % config.num_attention_heads
            or config.num_attention_heads % config.num_key_value_heads
            or config.head_dim % 2
            or config.hidden_act != "relu2"
            or config.tie_word_embeddings is not True
            or type(config.rms_norm_eps) not in (float, int)
            or not 0 < config.rms_norm_eps < 1
            or type(config.rope_theta) not in (float, int)
            or config.rope_theta <= 0
        ):
            raise ValueError("Invalid or unsupported BitNet model dimensions")
        return config


def unpack_ternary_weights(
    packed: Tensor, dtype=torch.bfloat16, timings=None
) -> Tensor:
    """Unpack the upstream four-values-per-byte, output-row-interleaved layout."""
    if (
        not isinstance(packed, Tensor)
        or packed.dtype != torch.uint8
        or packed.ndim != 2
        or not packed.shape[0]
        or not packed.shape[1]
    ):
        raise ValueError("Expected a nonempty rank-two uint8 packed weight")
    rows = packed.shape[0]
    started = perf_counter() if timings is not None else None
    values = torch.empty(
        (rows * PACKED_VALUES, packed.shape[1]), dtype=torch.uint8, device=packed.device
    )
    if started is not None:
        timings["temporary_uint8_allocation_seconds"] += perf_counter() - started
        started = perf_counter()
    for index in range(PACKED_VALUES):
        values[index * rows : (index + 1) * rows] = (packed >> (2 * index)) & 3
    if (values == 3).any().item():
        raise ValueError("Packed weight contains a non-ternary code")
    if started is not None:
        timings["packed_byte_decode_and_validation_seconds"] += perf_counter() - started
        started = perf_counter()
    values = values.to(dtype)
    if started is not None:
        timings["temporary_bf16_allocation_and_conversion_seconds"] += (
            perf_counter() - started
        )
    return values.sub_(1)


def validate_packed_ternary_weights(packed: Tensor):
    """Check every 2-bit symbol without expanding the packed matrix."""
    if (
        not isinstance(packed, Tensor)
        or packed.dtype != torch.uint8
        or packed.ndim != 2
        or not packed.numel()
    ):
        raise ValueError("Expected a nonempty rank-two uint8 packed weight")
    if ((packed & (packed >> 1) & 0x55) != 0).any().item():
        raise ValueError("Packed weight contains a non-ternary code")


def quantize_activations(inputs: Tensor):
    """Upstream symmetric per-token absmax quantization with dequantized output."""
    if not inputs.is_floating_point() or not inputs.numel():
        raise ValueError("BitNet activations must be nonempty floating point tensors")
    dtype = inputs.dtype
    values = inputs.float()
    scale = 127 / values.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    quantized = (values * scale).round().clamp(-128, 127) / scale
    return quantized.to(dtype), scale


def quantize_activations_int8(inputs: Tensor):
    """Return upstream per-token int8 values and their pre-dequantization scale."""
    if not inputs.is_floating_point() or not inputs.numel():
        raise ValueError("BitNet activations must be nonempty floating point tensors")
    values = inputs.float()
    scale = 127 / values.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    quantized = (values * scale).round().clamp(-128, 127).to(torch.int8)
    return quantized, scale


def quantize_activations_fixed(inputs: Tensor, profile_timings=None):
    """Convert upstream BF16-dequantized activations to exact per-row integers."""
    if profile_timings is not None:
        profile_timings["activation_quantization_calls"] = (
            profile_timings.get("activation_quantization_calls", 0) + 1
        )
    quantize_started = perf_counter() if profile_timings is not None else None
    dequantized, _ = quantize_activations(inputs)
    if quantize_started is not None:
        profile_timings["activation_quantization_seconds"] = profile_timings.get(
            "activation_quantization_seconds", 0.0
        ) + (perf_counter() - quantize_started)
    conversion_started = perf_counter() if profile_timings is not None else None
    rows = dequantized.reshape(-1, inputs.shape[-1])
    maximum = rows.float().abs().amax(dim=-1)
    _, exponent = torch.frexp(maximum)
    # q/127 spans at most eight exponent steps; 7 BF16 mantissa bits need 14 more.
    shift = 14 - exponent
    fixed = torch.ldexp(rows.float(), shift[:, None]).round().to(torch.int32)
    if conversion_started is not None:
        profile_timings["activation_conversion_preparation_seconds"] = (
            profile_timings.get("activation_conversion_preparation_seconds", 0.0)
            + (perf_counter() - conversion_started)
        )
    contiguous_started = perf_counter() if profile_timings is not None else None
    fixed = fixed.contiguous()
    if contiguous_started is not None:
        profile_timings["activation_contiguous_preparation_seconds"] = (
            profile_timings.get("activation_contiguous_preparation_seconds", 0.0)
            + (perf_counter() - contiguous_started)
        )
    return fixed, exponent


def _tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        # Inference-mode tensors do not carry a version counter. Reuse remains
        # scoped to an internal projection group and is never retained forward-to-forward.
        return None


class _SharedActivationQuantization:
    """One tensor's quantized form, valid only inside an explicit projection group."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.version = _tensor_version(inputs)
        self.version_tracked = self.version is not None
        self.quantized = None

    def get(self, inputs, profile_timings):
        if inputs is not self.inputs:
            return None
        version = self.version
        if self.version_tracked:
            version = _tensor_version(inputs)
            if version != self.version:
                # A normal in-place activation mutation invalidates the scoped value.
                self.quantized = None
                self.version = version
                self.version_tracked = version is not None
        if self.quantized is None:
            self.quantized = quantize_activations_fixed(
                inputs, profile_timings=profile_timings
            )
        elif profile_timings is not None:
            profile_timings["activation_quantization_reuse_hits"] = (
                profile_timings.get("activation_quantization_reuse_hits", 0) + 1
            )
        return self.quantized


def _shared_activation_group_enabled(projections):
    module_api = torch.nn.modules.module
    if getattr(module_api, "_global_forward_pre_hooks", {}) or getattr(
        module_api, "_global_forward_hooks", {}
    ):
        return False
    return bool(projections) and all(
        type(module) is BitLinear
        and module.execution_backend is not None
        and getattr(
            module.execution_backend,
            "supports_shared_activation_quantization",
            False,
        )
        and module.shared_activation_quantization
        and not module._forward_pre_hooks
        and not module._forward_hooks
        for module in projections
    )


@contextmanager
def _shared_activation_quantization_group(inputs, projections):
    if not _shared_activation_group_enabled(projections):
        yield
        return
    group = _SharedActivationQuantization(inputs)
    token = _SHARED_ACTIVATION_QUANTIZATION.set(group)
    try:
        yield
    finally:
        _SHARED_ACTIVATION_QUANTIZATION.reset(token)


def _shared_quantized_activations(inputs, profile_timings=None):
    group = _SHARED_ACTIVATION_QUANTIZATION.get()
    if group is None:
        return None
    return group.get(inputs, profile_timings)


class BitLinear(nn.Module):
    """Packed-weight BitLinear reference; expands one projection per call."""

    def __init__(self, in_features, out_features, dtype=torch.bfloat16):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or out_features % PACKED_VALUES:
            raise ValueError(
                "BitLinear dimensions must be positive and output divisible by four"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.register_buffer(
            "weight", torch.empty(out_features // 4, in_features, dtype=torch.uint8)
        )
        self.register_buffer("weight_scale", torch.ones(1, dtype=dtype))
        self.profile_timings = None
        self.execution_backend = None
        self.shared_activation_quantization = False

    def forward(self, inputs):
        if inputs.shape[-1] != self.in_features:
            raise ValueError("BitLinear input width mismatch")
        if self.execution_backend is not None:
            started = perf_counter() if self.profile_timings is not None else None
            backend_wall_before = (
                self.profile_timings.get("packed_backend_linear_wall_seconds", 0.0)
                if self.profile_timings is not None
                else 0.0
            )
            shared_quantization_seconds = 0.0
            if not self.shared_activation_quantization:
                output = self.execution_backend.linear(
                    inputs,
                    self.weight,
                    self.out_features,
                    self.weight_scale,
                    self.profile_timings,
                )
            else:
                quantization_before = (
                    self.profile_timings.get("activation_quantization_seconds", 0.0)
                    if self.profile_timings is not None
                    else 0.0
                )
                quantized = _shared_quantized_activations(inputs, self.profile_timings)
                if self.profile_timings is not None:
                    shared_quantization_seconds = max(
                        0.0,
                        self.profile_timings.get("activation_quantization_seconds", 0.0)
                        - quantization_before,
                    )
                output = (
                    self.execution_backend.linear(
                        inputs,
                        self.weight,
                        self.out_features,
                        self.weight_scale,
                        self.profile_timings,
                    )
                    if quantized is None
                    else self.execution_backend.linear(
                        inputs,
                        self.weight,
                        self.out_features,
                        self.weight_scale,
                        self.profile_timings,
                        _quantized_activations=quantized,
                    )
                )
            if started is not None:
                wrapper_wall = perf_counter() - started
                backend_wall = (
                    self.profile_timings.get("packed_backend_linear_wall_seconds", 0.0)
                    - backend_wall_before
                )
                self.profile_timings["packed_kernel_seconds"] += wrapper_wall
                self.profile_timings["python_backend_dispatch_overhead_seconds"] = (
                    self.profile_timings.get(
                        "python_backend_dispatch_overhead_seconds", 0.0
                    )
                    + max(
                        0.0,
                        wrapper_wall - backend_wall - shared_quantization_seconds,
                    )
                )
            return output
        if self.profile_timings is None:
            activations, _ = quantize_activations(inputs)
            weights = unpack_ternary_weights(self.weight, self.dtype)
            return F.linear(activations.to(self.dtype), weights) * self.weight_scale
        started = perf_counter()
        activations, _ = quantize_activations(inputs)
        self.profile_timings["activation_quantization_seconds"] += (
            perf_counter() - started
        )
        started = perf_counter()
        weights = unpack_ternary_weights(self.weight, self.dtype, self.profile_timings)
        self.profile_timings["packed_weight_unpack_seconds"] += perf_counter() - started
        started = perf_counter()
        result = F.linear(activations.to(self.dtype), weights)
        self.profile_timings["matrix_multiplication_seconds"] += (
            perf_counter() - started
        )
        started = perf_counter()
        result = result * self.weight_scale
        self.profile_timings["output_rescaling_seconds"] += perf_counter() - started
        return result


class BitNetRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, inputs):
        dtype = inputs.dtype
        values = inputs.float()
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


def _rotate_half(inputs):
    first, second = inputs.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class _Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, head_dim = config.hidden_size, config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.scale = head_dim**-0.5
        self.q_proj = BitLinear(width, self.heads * head_dim)
        self.k_proj = BitLinear(width, self.kv_heads * head_dim)
        self.v_proj = BitLinear(width, self.kv_heads * head_dim)
        self.o_proj = BitLinear(width, width)
        self.attn_sub_norm = BitNetRMSNorm(width, config.rms_norm_eps)
        self.profile_timings = None
        self.shared_activation_quantization = False

    def forward(self, inputs, cos, sin, previous, cached_mask):
        batch, time, width = inputs.shape
        head_dim = width // self.heads
        if self.shared_activation_quantization:
            with _shared_activation_quantization_group(
                inputs, (self.q_proj, self.k_proj, self.v_proj)
            ):
                q = (
                    self.q_proj(inputs)
                    .view(batch, time, self.heads, head_dim)
                    .transpose(1, 2)
                )
                k = (
                    self.k_proj(inputs)
                    .view(batch, time, self.kv_heads, head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self.v_proj(inputs)
                    .view(batch, time, self.kv_heads, head_dim)
                    .transpose(1, 2)
                )
        else:
            q = (
                self.q_proj(inputs)
                .view(batch, time, self.heads, head_dim)
                .transpose(1, 2)
            )
            k = (
                self.k_proj(inputs)
                .view(batch, time, self.kv_heads, head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(inputs)
                .view(batch, time, self.kv_heads, head_dim)
                .transpose(1, 2)
            )
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        if previous is not None:
            started = perf_counter() if self.profile_timings is not None else None
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
            if started is not None:
                self.profile_timings["kv_cache_concat_seconds"] += (
                    perf_counter() - started
                )
        if self.groups != 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if previous is None:
            causal = torch.ones(
                time, time, dtype=torch.bool, device=inputs.device
            ).triu(1)
            scores = scores.masked_fill(causal, float("-inf"))
        elif cached_mask is not None:
            scores = scores.masked_fill(~cached_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attended = (
            torch.matmul(weights, v)
            .transpose(1, 2)
            .contiguous()
            .view(batch, time, width)
        )
        return self.o_proj(self.attn_sub_norm(attended)), (
            k[:, :: self.groups] if self.groups != 1 else k,
            v[:, :: self.groups] if self.groups != 1 else v,
        )


class _Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = BitNetRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = BitNetRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = _Attention(config)
        self.mlp = nn.Module()
        self.mlp.gate_proj = BitLinear(config.hidden_size, config.intermediate_size)
        self.mlp.up_proj = BitLinear(config.hidden_size, config.intermediate_size)
        self.mlp.down_proj = BitLinear(config.intermediate_size, config.hidden_size)
        self.mlp.ffn_sub_norm = BitNetRMSNorm(
            config.intermediate_size, config.rms_norm_eps
        )
        self.profile_timings = None
        self.shared_activation_quantization = False

    def forward(self, inputs, cos, sin, previous, cached_mask):
        started = perf_counter() if self.profile_timings is not None else None
        attention, cache = self.self_attn(
            self.input_layernorm(inputs), cos, sin, previous, cached_mask
        )
        if started is not None:
            self.profile_timings["attention_seconds"] += perf_counter() - started
        hidden = inputs + attention
        started = perf_counter() if self.profile_timings is not None else None
        mlp_input = self.post_attention_layernorm(hidden)
        if self.shared_activation_quantization:
            with _shared_activation_quantization_group(
                mlp_input, (self.mlp.gate_proj, self.mlp.up_proj)
            ):
                gate = F.relu(self.mlp.gate_proj(mlp_input)).square()
                up = self.mlp.up_proj(mlp_input)
        else:
            gate = F.relu(self.mlp.gate_proj(mlp_input)).square()
            up = self.mlp.up_proj(mlp_input)
        activated = gate * up
        output = hidden + self.mlp.down_proj(self.mlp.ffn_sub_norm(activated))
        if started is not None:
            self.profile_timings["feed_forward_seconds"] += perf_counter() - started
        return output, cache


class BitNetModel(nn.Module):
    architecture = ARCHITECTURE

    def __init__(self, config):
        super().__init__()
        self._config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=torch.bfloat16
        )
        self.layers = nn.ModuleList(
            _Block(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = BitNetRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.requires_grad_(False)
        self.eval()
        self.execution_backend_name = "reference"
        self._share_activation_quantization = False
        object.__setattr__(self, "_prefill_model", None)
        self._prefill_device = None
        self._release_prefill_model_after_prefill = False
        self._prefill_signature = None
        self._hybrid_lock = RLock()
        self._hybrid_metrics = _empty_hybrid_metrics()

    @property
    def config(self):
        return self._config

    @property
    def embedding(self):
        return self.embed_tokens

    @property
    def effective_native_worker_count(self):
        backend = next(
            (
                module.execution_backend
                for module in self.modules()
                if isinstance(module, BitLinear)
                and module.execution_backend is not None
            ),
            None,
        )
        return backend.effective_worker_count if backend is not None else None

    def set_execution_backend(self, name, *, threads=None):
        from .bitnet_backend import resolve_backend

        if name != "reference" and self.embed_tokens.weight.device.type != "cpu":
            raise RuntimeError(
                "Packed BitNet CPU backends cannot execute on accelerators"
            )
        backend = resolve_backend(name)
        if backend is not None and backend.threaded:
            backend.thread_count = (
                torch.get_num_threads() if threads is None else threads
            )
            if type(backend.thread_count) is not int or backend.thread_count < 1:
                raise ValueError("Native worker count must be a positive integer")
        for module in self.modules():
            if isinstance(module, BitLinear):
                module.execution_backend = backend
                module.shared_activation_quantization = (
                    self._share_activation_quantization
                )
            elif isinstance(module, (_Attention, _Block)):
                module.shared_activation_quantization = (
                    self._share_activation_quantization
                )
        self.execution_backend_name = "reference" if backend is None else backend.name
        self.native_worker_count = (
            backend.thread_count if backend is not None and backend.threaded else 1
        )
        return self.execution_backend_name

    def set_shared_activation_quantization(self, enabled):
        """Opt in to exact quantized-activation reuse inside QKV/gate-up groups."""
        if type(enabled) is not bool:
            raise ValueError("Shared activation quantization setting must be boolean")
        linears = [module for module in self.modules() if isinstance(module, BitLinear)]
        if enabled and (
            not linears
            or any(
                module.execution_backend is None
                or not getattr(
                    module.execution_backend,
                    "supports_shared_activation_quantization",
                    False,
                )
                for module in linears
            )
        ):
            raise RuntimeError(
                "Shared activation quantization requires a native packed backend"
            )
        self._share_activation_quantization = enabled
        for module in linears:
            module.shared_activation_quantization = enabled
        for module in self.modules():
            if isinstance(module, (_Attention, _Block)):
                module.shared_activation_quantization = enabled
        return self._share_activation_quantization

    def configure_hybrid(
        self,
        *,
        prefill_device,
        decode_backend="packed-avx2-threaded",
        threads=None,
        release_prefill_model_after_prefill=False,
    ):
        """Keep packed CPU weights for decode and prepare a GPU reference replica."""
        device = _validate_device(prefill_device)
        if device.type != "cuda":
            raise ValueError("Hybrid BitNet requires CUDA/HIP prefill and CPU decode")
        if self.embed_tokens.weight.device.type != "cpu":
            raise ValueError("Hybrid BitNet decode model must reside on CPU")
        if type(release_prefill_model_after_prefill) is not bool:
            raise ValueError("release_prefill_model_after_prefill must be boolean")
        self._prefill_device = device
        self._release_prefill_model_after_prefill = release_prefill_model_after_prefill
        self._hybrid_metrics = _empty_hybrid_metrics()
        try:
            self.set_execution_backend(decode_backend, threads=threads)
            self._ensure_prefill_model()
        except Exception:
            self.release_prefill_model()
            self._prefill_device = None
            self._prefill_signature = None
            self.set_execution_backend("reference")
            raise
        return self

    def _weight_signature(self):
        return tuple(
            (id(tensor), tensor.device, tensor.dtype, tensor._version)
            for tensor in (*self.parameters(), *self.buffers())
        )

    @staticmethod
    def _tensor_bytes(tensors):
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def _ensure_prefill_model(self):
        signature = self._weight_signature()
        if self._prefill_model is not None and signature == self._prefill_signature:
            return self._prefill_model
        object.__setattr__(self, "_prefill_model", None)
        started = perf_counter()
        try:
            with torch.device("meta"):
                prefill_model = BitNetModel(self.config)
            gpu_state = {
                name: tensor.to(self._prefill_device)
                for name, tensor in self.state_dict().items()
            }
            prefill_model.load_state_dict(gpu_state, strict=True, assign=True)
            prefill_model.eval()
        except Exception as error:
            raise RuntimeError(
                "Could not prepare the BitNet GPU prefill replica; the CPU model remains available"
            ) from error
        object.__setattr__(self, "_prefill_model", prefill_model)
        self._prefill_signature = signature
        self._hybrid_metrics["gpu_model_preparation_seconds"] += (
            perf_counter() - started
        )
        self._hybrid_metrics["gpu_model_preparation_count"] += 1
        self._hybrid_metrics["gpu_model_storage_bytes"] = self._tensor_bytes(
            tensor
            for tensor in (*prefill_model.parameters(), *prefill_model.buffers())
            if tensor.device == self._prefill_device
        )
        return prefill_model

    @staticmethod
    def _cache_bytes(cache):
        return sum(
            tensor.numel() * tensor.element_size()
            for layer in cache
            for tensor in layer
        )

    @staticmethod
    def _cache_layout(cache):
        return [
            [
                {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "stride": list(tensor.stride()),
                    "contiguous": tensor.is_contiguous(),
                    "storage_bytes": tensor.untyped_storage().nbytes(),
                }
                for tensor in layer
            ]
            for layer in cache
        ]

    @staticmethod
    def _move_cache(cache, device):
        return tuple(tuple(tensor.to(device) for tensor in layer) for layer in cache)

    def _hybrid_prefill(self, tokens, *, last_logits_only=False):
        if (
            not isinstance(tokens, Tensor)
            or tokens.ndim != 2
            or tokens.dtype != torch.long
            or not tokens.size(0)
            or not 1 <= tokens.size(1) <= self.config.max_seq_len
        ):
            raise TokenValidationError(
                "Expected nonempty int64 [batch, sequence] tokens within max_position_embeddings"
            )
        if tokens.device != self.embed_tokens.weight.device:
            raise TokenValidationError(
                "Hybrid BitNet input tokens must be on the CPU decode device"
            )
        if torch.any((tokens < 0) | (tokens >= self.config.vocab_size)).item():
            raise TokenValidationError("Token ID is outside the BitNet vocabulary")
        with self._hybrid_lock:
            try:
                prefill_model = self._ensure_prefill_model()
                input_started = perf_counter()
                gpu_tokens = tokens.to(self._prefill_device)
                self._hybrid_metrics["input_token_transfer_seconds"] += (
                    perf_counter() - input_started
                )
                if gpu_tokens.device != tokens.device:
                    self._hybrid_metrics["input_token_transfer_bytes"] += (
                        tokens.numel() * tokens.element_size()
                    )
                prefill_started = perf_counter()
                device_started = device_finished = None
                if self._prefill_device.type == "cuda":
                    device_started = torch.cuda.Event(enable_timing=True)
                    device_finished = torch.cuda.Event(enable_timing=True)
                    device_started.record()
                score = (
                    prefill_model.forward_with_kv_last
                    if last_logits_only
                    else prefill_model.forward_with_kv
                )
                logits, gpu_cache = score(gpu_tokens)
                self._hybrid_metrics["gpu_prefill_seconds"] += (
                    perf_counter() - prefill_started
                )
                if device_finished is not None:
                    device_finished.record()
                if (
                    logits.device != self._prefill_device
                    or logits.shape
                    != (
                        tokens.size(0),
                        1 if last_logits_only else tokens.size(1),
                        self.config.vocab_size,
                    )
                    or logits.dtype != self.embed_tokens.weight.dtype
                    or len(gpu_cache) != self.config.layers
                ):
                    raise RuntimeError("GPU prefill returned invalid logits or cache")
                for key, value in gpu_cache:
                    if (
                        key.device != self._prefill_device
                        or value.device != self._prefill_device
                        or key.ndim != 4
                        or key.shape != value.shape
                        or key.dtype != value.dtype
                        or key.size(0) != tokens.size(0)
                        or key.size(1) != self.config.num_key_value_heads
                        or key.size(2) != tokens.size(1)
                        or key.size(3) != self.config.head_dim
                    ):
                        raise RuntimeError(
                            "GPU prefill returned an invalid KV-cache tensor"
                        )
                self._hybrid_metrics["gpu_kv_cache_bytes"] = self._cache_bytes(
                    gpu_cache
                )
                self._hybrid_metrics["gpu_kv_cache_layout"] = self._cache_layout(
                    gpu_cache
                )
                sync_started = perf_counter()
                if self._prefill_device.type == "cuda":
                    torch.cuda.synchronize(self._prefill_device)
                    self._hybrid_metrics["gpu_prefill_device_seconds"] += (
                        device_started.elapsed_time(device_finished) / 1000
                    )
                self._hybrid_metrics["prefill_synchronization_seconds"] += (
                    perf_counter() - sync_started
                )
                transfer_started = perf_counter()
                cpu_cache = self._move_cache(gpu_cache, torch.device("cpu"))
                self._hybrid_metrics["kv_cache_transfer_seconds"] += (
                    perf_counter() - transfer_started
                )
                logits_transfer_started = perf_counter()
                cpu_logits = logits.to("cpu")
                self._hybrid_metrics["prefill_logits_transfer_seconds"] += (
                    perf_counter() - logits_transfer_started
                )
                if logits.device.type != "cpu":
                    self._hybrid_metrics["kv_cache_transfer_bytes"] += (
                        self._cache_bytes(gpu_cache)
                    )
                    self._hybrid_metrics["prefill_logits_transfer_bytes"] += (
                        logits.numel() * logits.element_size()
                    )
                self._hybrid_metrics["cpu_kv_cache_bytes"] = self._cache_bytes(
                    cpu_cache
                )
                self._hybrid_metrics["cpu_kv_cache_layout"] = self._cache_layout(
                    cpu_cache
                )
                if self._prefill_device.type == "cuda":
                    self._hybrid_metrics["gpu_peak_memory_allocated_bytes"] = max(
                        self._hybrid_metrics["gpu_peak_memory_allocated_bytes"],
                        torch.cuda.max_memory_allocated(self._prefill_device),
                    )
                return cpu_logits, cpu_cache
            except TokenValidationError:
                raise
            except Exception as error:
                raise RuntimeError(
                    "Hybrid BitNet prefill or cache transfer failed; the session cache was invalidated and can be prefetched again"
                ) from error
            finally:
                if self._release_prefill_model_after_prefill:
                    self.release_prefill_model()

    def release_prefill_model(self):
        """Drop the resident GPU replica without clearing the CUDA allocator."""
        with self._hybrid_lock:
            object.__setattr__(self, "_prefill_model", None)
            self._hybrid_metrics["gpu_model_storage_bytes"] = 0

    def disable_hybrid(self):
        """Return to CPU prefill/decode after a device transition failure."""
        with self._hybrid_lock:
            self.release_prefill_model()
            self._prefill_device = None
            self._prefill_signature = None
            self._release_prefill_model_after_prefill = False

    def execution_modules(self):
        modules = list(self.modules())
        if self._prefill_model is not None:
            modules.extend(self._prefill_model.modules())
        return modules

    def hybrid_statistics(self):
        if self._prefill_device is None:
            return {}
        metrics = dict(self._hybrid_metrics)
        cpu_tensors = (*self.parameters(), *self.buffers())
        metrics.update(
            {
                "hybrid_execution": True,
                "prefill_device": str(self._prefill_device),
                "decode_device": "cpu",
                "prefill_backend": "reference",
                "decode_backend": self.execution_backend_name,
                "cpu_model_storage_bytes": self._tensor_bytes(
                    tensor for tensor in cpu_tensors if tensor.device.type == "cpu"
                ),
                "gpu_model_storage_bytes": self._hybrid_metrics[
                    "gpu_model_storage_bytes"
                ],
                "temporary_gpu_bf16_projection_peak_estimate_bytes": max(
                    (
                        module.in_features * module.out_features * 3
                        for module in self.modules()
                        if isinstance(module, BitLinear)
                    ),
                    default=0,
                ),
            }
        )
        return metrics

    def forward(self, tokens):
        return self.forward_with_kv(tokens)[0]

    def forward_with_kv_last(self, tokens, previous=None, *, adapters=None):
        """Return only final-position logits while preserving the full KV cache."""
        return self.forward_with_kv(
            tokens, previous, adapters=adapters, last_logits_only=True
        )

    @torch.inference_mode()
    def _wrap_variable_length_cache(self, cache, *, adapters=None):
        """Tag an unpadded batch-one cache for the CPU/native decode path."""
        if adapters is not None:
            raise ValueError("BitNet does not support BNNMS adapters")
        batch_size, _ = self._validate_previous(cache)
        if batch_size != 1:
            raise TokenValidationError(
                "A variable-length cache state must own exactly one batch member"
            )
        return make_variable_length_state(
            cache,
            architecture=self.architecture,
            config_signature=model_config_signature(self.architecture, self.config),
            adapter_signature=(),
        )

    @torch.inference_mode()
    def _forward_variable_length_decode(
        self,
        tokens,
        previous_states,
        prefix_lengths,
        *,
        adapters=None,
        padding_value=0.0,
    ):
        """Decode one token per member with compact-GQA temporary padded KV.

        Hybrid BitNet continues on the established CPU model when unpadded
        states are supplied. GPU prefill is not entered for cached continuation.
        """
        if adapters is not None:
            raise ValueError("BitNet does not support BNNMS adapters")
        try:
            batch_size = validate_single_token_input(
                tokens,
                reference=self.embed_tokens.weight,
                vocab_size=self.config.vocab_size,
                model_name="BitNet",
            )
            config_signature = model_config_signature(self.architecture, self.config)
            padded_previous, lengths, padded_width = pack_variable_length_states(
                previous_states,
                prefix_lengths,
                architecture=self.architecture,
                config_signature=config_signature,
                adapter_signature=(),
                layers=self.config.layers,
                kv_heads=self.config.num_key_value_heads,
                head_dim=self.config.head_dim,
                max_seq_len=self.config.max_seq_len,
                device=self.embed_tokens.weight.device,
                dtype=self.embed_tokens.weight.dtype,
                padding_value=padding_value,
            )
        except (TypeError, ValueError) as error:
            raise TokenValidationError(str(error)) from error
        cached_batch, cached_width = self._validate_previous(padded_previous)
        if cached_batch != batch_size or cached_width != padded_width:
            raise TokenValidationError(
                "Variable-length cache batch layout is inconsistent"
            )

        positions = torch.tensor(lengths, device=tokens.device, dtype=torch.float32)
        inv_freq = 1.0 / self.config.rope_theta ** (
            torch.arange(
                0, self.config.head_dim, 2, device=tokens.device, dtype=torch.float32
            )
            / self.config.head_dim
        )
        frequencies = positions[:, None] * inv_freq[None, :]
        phases = torch.cat((frequencies, frequencies), dim=-1)
        cos, sin = phases.cos()[:, None, None, :], phases.sin()[:, None, None, :]
        cached_mask = prefix_visibility_mask(
            lengths, padded_width, device=tokens.device
        )
        hidden = self.embed_tokens(tokens)
        padded_cache = []
        for index, layer in enumerate(self.layers):
            hidden, layer_cache = layer(
                hidden,
                cos.to(hidden.dtype),
                sin.to(hidden.dtype),
                padded_previous[index],
                cached_mask,
            )
            padded_cache.append(layer_cache)
        logits = F.linear(self.norm(hidden), self.embed_tokens.weight)
        try:
            states = unpack_variable_length_cache(
                tuple(padded_cache),
                lengths,
                padded_width,
                architecture=self.architecture,
                config_signature=config_signature,
                adapter_signature=(),
            )
        except (TypeError, ValueError) as error:
            raise TokenValidationError(str(error)) from error
        return logits, states

    def _validate_previous(self, previous):
        if (
            not isinstance(previous, (tuple, list))
            or len(previous) != self.config.layers
        ):
            raise TokenValidationError("Expected one cache entry per layer")
        expected_device = self.embed_tokens.weight.device
        expected_dtype = self.embed_tokens.weight.dtype
        expected_heads = self.config.num_key_value_heads
        expected_head_width = self.config.head_dim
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

    def forward_with_kv(
        self, tokens, previous=None, *, adapters=None, last_logits_only=False
    ):
        if adapters is not None:
            raise ValueError("BitNet does not support BNNMS adapters")
        if previous is None and self._prefill_device is not None:
            return self._hybrid_prefill(tokens, last_logits_only=last_logits_only)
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
                "Expected nonempty [batch, sequence] tokens within max_position_embeddings"
            )
        if (
            tokens.dtype != torch.long
            or tokens.device != self.embed_tokens.weight.device
        ):
            raise TokenValidationError("Tokens must be int64 on the BitNet device")
        if previous is not None and tokens.size(0) != cached_batch:
            raise TokenValidationError(
                "Cached suffix batch size must match the previous cache"
            )
        if torch.is_autocast_enabled(tokens.device.type):
            raise TokenValidationError("Autocast is unsupported for BitNet inference")
        if ((tokens < 0) | (tokens >= self.config.vocab_size)).any().item():
            raise TokenValidationError("Token IDs must be within the BitNet vocabulary")

        positions = torch.arange(
            offset, offset + tokens.size(1), device=tokens.device, dtype=torch.float32
        )
        inv_freq = 1.0 / self.config.rope_theta ** (
            torch.arange(
                0, self.config.head_dim, 2, device=tokens.device, dtype=torch.float32
            )
            / self.config.head_dim
        )
        frequencies = positions[:, None] * inv_freq
        phases = torch.cat((frequencies, frequencies), dim=-1)
        cos, sin = phases.cos()[None, None], phases.sin()[None, None]
        cached_mask = None
        if previous is not None and tokens.size(1) > 1:
            key_positions = torch.arange(offset + tokens.size(1), device=tokens.device)
            query_end_positions = offset + torch.arange(
                tokens.size(1), device=tokens.device
            )
            cached_mask = (
                key_positions.unsqueeze(0) <= query_end_positions.unsqueeze(1)
            )[None, None, :, :]
        x = self.embed_tokens(tokens)
        cache = []
        for index, layer in enumerate(self.layers):
            x, state = layer(
                x,
                cos.to(x.dtype),
                sin.to(x.dtype),
                None if previous is None else previous[index],
                cached_mask,
            )
            cache.append(state)
        hidden = self.norm(x)
        if last_logits_only:
            hidden = hidden[:, -1:, :]
        result = F.linear(hidden, self.embed_tokens.weight), tuple(cache)
        if self._prefill_device is not None:
            self._hybrid_metrics["cpu_kv_cache_bytes"] = self._cache_bytes(result[1])
            self._hybrid_metrics["cpu_kv_cache_layout"] = self._cache_layout(result[1])
        return result


def _file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_device(device):
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("BitNet supports CPU and PyTorch CUDA/HIP devices only")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("BitNet accelerator requested but CUDA/HIP is unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(
                    "BitNet requires BF16 support on the selected CUDA/HIP device"
                )
    return device


def load_bitnet(
    path, *, device="cpu", backend="reference", timings=None, native_threads=None
):
    """Load only the pinned Microsoft packed Safetensors artifact and config."""
    device = _validate_device(device)
    if backend in {"packed-scalar", "packed-avx2"} and device.type != "cpu":
        raise RuntimeError(f"{backend} is a CPU-only execution backend")
    if backend == "auto" and device.type != "cpu":
        backend = "reference"
    path = Path(path)
    if path.is_dir():
        directory = path
        weights_path = directory / "model.safetensors"
    elif path.name == "model.safetensors":
        directory = path.parent
        weights_path = path
    else:
        raise ValueError(
            "Pass the official BitNet model directory or model.safetensors path"
        )
    verify_start = perf_counter()
    for name, expected_hash in (
        ("config.json", HF_CONFIG_SHA256),
        ("tokenizer.json", HF_TOKENIZER_SHA256),
        ("tokenizer_config.json", HF_TOKENIZER_CONFIG_SHA256),
        ("special_tokens_map.json", HF_SPECIAL_TOKENS_SHA256),
    ):
        artifact = directory / name
        if _file_sha256(artifact) != expected_hash:
            raise ValueError(f"Unsupported or damaged BitNet snapshot file: {name}")
    config = BitNetConfig.read(directory / "config.json")
    if _file_sha256(weights_path) != HF_WEIGHTS_SHA256:
        raise ValueError(
            f"Unsupported or damaged BitNet weights; expected pinned HF revision {HF_REVISION}"
        )
    if timings is not None:
        timings["integrity_verification_seconds"] = perf_counter() - verify_start
    construction_start = perf_counter()
    with torch.device("meta"):
        model = BitNetModel(config)
    expected = model.state_dict()
    if timings is not None:
        timings["model_construction_seconds"] = perf_counter() - construction_start
    load_start = perf_counter()
    state = {}
    with safe_open(weights_path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if metadata.get("format") != "pt":
            raise ValueError("Unsupported BitNet Safetensors metadata")
        checkpoint_names = {f"model.{name}" for name in expected}
        if set(file.keys()) != checkpoint_names:
            raise ValueError(
                "BitNet checkpoint tensor names do not match the pinned architecture"
            )
        for name, template in expected.items():
            tensor = file.get_tensor(f"model.{name}")
            if tensor.shape != template.shape or tensor.dtype != template.dtype:
                raise ValueError(f"Incompatible BitNet checkpoint tensor: {name}")
            if name.endswith(".weight") and tensor.dtype == torch.uint8:
                validate_packed_ternary_weights(tensor)
            state[name] = tensor
    if timings is not None:
        timings["safetensors_loading_seconds"] = perf_counter() - load_start
    assignment_start = perf_counter()
    model.load_state_dict(state, strict=True, assign=True)
    model = model.to(device=device)
    if timings is not None:
        timings["checkpoint_assignment_seconds"] = perf_counter() - assignment_start
    backend_start = perf_counter()
    model.set_execution_backend(backend, threads=native_threads)
    if timings is not None:
        timings["backend_setup_seconds"] = perf_counter() - backend_start
    return model
