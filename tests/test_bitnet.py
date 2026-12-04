import json
from contextlib import nullcontext

import pytest
import torch
from torch.nn import functional as F

from bananamilkshakes.core import model_loader
from bananamilkshakes.core.bitnet import (
    BitLinear,
    BitNetConfig,
    BitNetModel,
    _validate_device,
    quantize_activations,
    unpack_ternary_weights,
)
from bananamilkshakes.core.model_loader import load_model
from bananamilkshakes.runtime.inference import CacheState, InferenceSession


def pack(weights):
    values = (weights + 1).to(torch.uint8)
    rows = values.shape[0] // 4
    result = torch.zeros((rows, values.shape[1]), dtype=torch.uint8)
    for index in range(4):
        result |= values[index * rows : (index + 1) * rows] << (2 * index)
    return result


def reference_quant(inputs):
    values = inputs.to(torch.float32)
    scale = 127 / torch.clamp(values.abs().amax(-1, keepdim=True), min=1e-5)
    return ((values * scale).round().clamp(-128, 127) / scale).to(inputs.dtype)


def test_bitlinear_hand_calculated_and_zero_activation():
    weights = torch.tensor([[1], [0], [-1], [1]], dtype=torch.int8)
    layer = BitLinear(1, 4)
    layer.weight.copy_(pack(weights))
    layer.weight_scale.fill_(2)
    inputs = torch.tensor([[1]], dtype=torch.bfloat16)
    assert torch.equal(unpack_ternary_weights(layer.weight), weights.to(torch.bfloat16))
    assert torch.equal(
        layer(inputs), torch.tensor([[2, 0, -2, 2]], dtype=torch.bfloat16)
    )
    quantized, scale = quantize_activations(torch.zeros((1, 4), dtype=torch.bfloat16))
    assert (
        torch.equal(quantized, torch.zeros_like(quantized))
        and torch.isfinite(scale).all()
    )
    with pytest.raises(ValueError, match="non-ternary"):
        unpack_ternary_weights(torch.full((1, 1), 255, dtype=torch.uint8))


def test_bitlinear_profile_matches_unprofiled_output():
    layer = BitLinear(2, 4)
    layer.weight.copy_(pack(torch.tensor([[1, 0], [-1, 1], [0, -1], [1, 1]])))
    inputs = torch.tensor([[1.0, -0.5]], dtype=torch.bfloat16)
    expected = layer(inputs)
    timings = {
        name: 0.0
        for name in (
            "activation_quantization_seconds",
            "packed_weight_unpack_seconds",
            "temporary_uint8_allocation_seconds",
            "packed_byte_decode_and_validation_seconds",
            "temporary_bf16_allocation_and_conversion_seconds",
            "matrix_multiplication_seconds",
            "output_rescaling_seconds",
        )
    }
    layer.profile_timings = timings
    assert torch.equal(layer(inputs), expected)
    assert all(value >= 0 for value in timings.values())


def test_bitnet_device_selection_requires_available_bf16_backend(monkeypatch):
    assert _validate_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA/HIP is unavailable"):
        _validate_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(ValueError, match="requires BF16 support"):
        _validate_device("cuda")


def test_unindexed_cuda_device_resolves_to_current_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert _validate_device("cuda") == torch.device("cuda:2")


def tiny_model():
    config = BitNetConfig(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=7,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    model = BitNetModel(config)
    generator = torch.Generator().manual_seed(91)
    for layer in model.layers:
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            weights = torch.randint(
                -1,
                2,
                (module.out_features, module.in_features),
                generator=generator,
                dtype=torch.int8,
            )
            module.weight.copy_(pack(weights))
            module.weight_scale.fill_(0.75)
    return model


def _reference_forward(model, tokens, previous=None):
    """Small direct implementation of the pinned Transformers BitNet block math."""
    config = model.config
    offset = 0 if previous is None else previous[0][0].shape[2]
    positions = torch.arange(offset, offset + tokens.shape[1], dtype=torch.float32)
    frequencies = positions[:, None] / (
        config.rope_theta
        ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
    )
    phase = torch.cat((frequencies, frequencies), dim=-1)
    cos, sin = (
        phase.cos()[None, None].to(torch.bfloat16),
        phase.sin()[None, None].to(torch.bfloat16),
    )

    def norm(x, module):
        return module.weight * (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + module.eps)
        ).to(x.dtype)

    def linear(x, module):
        # Independent slow unpack, ordered as the upstream four interleaved row groups.
        packed = module.weight
        rows, width = packed.shape
        ternary = torch.empty((rows * 4, width), dtype=torch.bfloat16)
        for row in range(rows):
            for col in range(width):
                byte = int(packed[row, col])
                for part in range(4):
                    ternary[part * rows + row, col] = ((byte >> (2 * part)) & 3) - 1
        x_float = x.float()
        scale = 127 / x_float.abs().amax(-1, keepdim=True).clamp(min=1e-5)
        xq = ((x_float * scale).round().clamp(-128, 127) / scale).to(torch.bfloat16)
        return F.linear(xq, ternary) * module.weight_scale

    x = model.embed_tokens(tokens)
    cache = []
    for index, layer in enumerate(model.layers):
        residual = x
        z = norm(x, layer.input_layernorm)
        batch, time, _ = z.shape
        head_dim = config.head_dim
        q = (
            linear(z, layer.self_attn.q_proj)
            .view(batch, time, config.num_attention_heads, head_dim)
            .transpose(1, 2)
        )
        k = (
            linear(z, layer.self_attn.k_proj)
            .view(batch, time, config.num_key_value_heads, head_dim)
            .transpose(1, 2)
        )
        v = (
            linear(z, layer.self_attn.v_proj)
            .view(batch, time, config.num_key_value_heads, head_dim)
            .transpose(1, 2)
        )
        q = (
            q * cos
            + torch.cat((-q[..., head_dim // 2 :], q[..., : head_dim // 2]), -1) * sin
        )
        k = (
            k * cos
            + torch.cat((-k[..., head_dim // 2 :], k[..., : head_dim // 2]), -1) * sin
        )
        if previous is not None:
            k = torch.cat((previous[index][0], k), dim=2)
            v = torch.cat((previous[index][1], v), dim=2)
        cache.append((k, v))
        k = k.repeat_interleave(
            config.num_attention_heads // config.num_key_value_heads, dim=1
        )
        v = v.repeat_interleave(
            config.num_attention_heads // config.num_key_value_heads, dim=1
        )
        scores = q @ k.transpose(-2, -1) * head_dim**-0.5
        if previous is None:
            mask = torch.ones(time, time, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attended = (
            (probs @ v)
            .transpose(1, 2)
            .contiguous()
            .view(batch, time, config.hidden_size)
        )
        attended = linear(
            norm(attended, layer.self_attn.attn_sub_norm), layer.self_attn.o_proj
        )
        x = residual + attended
        residual = x
        y = norm(x, layer.post_attention_layernorm)
        gate = linear(y, layer.mlp.gate_proj)
        up = linear(y, layer.mlp.up_proj)
        y = F.relu(gate).square() * up
        x = residual + linear(norm(y, layer.mlp.ffn_sub_norm), layer.mlp.down_proj)
    normalized = norm(x, model.norm)
    return F.linear(normalized, model.embed_tokens.weight), tuple(cache)


def test_full_model_matches_independent_reference_and_cached_decoding():
    model = tiny_model()
    tokens = torch.tensor([[1, 4, 2, 7]])
    expected, _ = _reference_forward(model, tokens)
    actual, _ = model.forward_with_kv(tokens)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    session = InferenceSession(model)
    full = session.forward(tokens)
    step_scores = [session.prefill(tokens[:, :1])]
    for index in range(1, tokens.size(1)):
        step_scores.append(session.decode(tokens[:, index : index + 1]))
    torch.testing.assert_close(
        torch.cat(step_scores, dim=1), full, atol=0.03, rtol=0.03
    )
    assert session.cached_length == tokens.size(1)
    with pytest.raises(ValueError, match="incompatible"):
        session.load_adapter("incompatible", "unused.safetensors")
    with pytest.raises(ValueError, match="Token IDs"):
        session.prefill(torch.tensor([[13]]))
    assert session.cached_length == tokens.size(1)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        session.forward(torch.zeros((1, 8), dtype=torch.long))
    session.close()
    assert session.state.cache_state is CacheState.CLOSED


def test_bitnet_streaming_matches_non_streaming_generation():
    model = tiny_model()
    tokens = torch.tensor([[1, 4, 2]])
    regular, streaming = InferenceSession(model), InferenceSession(model)
    expected = regular.generate(tokens, 2)
    actual = torch.cat([tokens, *streaming.generate_stream(tokens, 2)], dim=1)
    assert torch.equal(actual, expected)
    regular.close()
    streaming.close()


def test_bitnet_config_rejects_nonmatching_format(tmp_path):
    config = {
        "architectures": ["BitNetForCausalLM"],
        "model_type": "bitnet",
        "vocab_size": 13,
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 7,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_act": "relu2",
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "bitnet",
            "linear_class": "autobitlinear",
            "quantization_mode": "offline",
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert BitNetConfig.read(path).hidden_size == 8
    config["quantization_config"]["linear_class"] = "unsupported"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="quantization format"):
        BitNetConfig.read(path)


def test_architecture_dispatch_selects_bitnet_loader(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bitnet"}))
    marker = object()
    monkeypatch.setattr(
        model_loader, "load_bitnet", lambda path, *, device, backend="reference": marker
    )
    assert load_model(tmp_path, device="cpu") is marker


def test_architecture_dispatch_preserves_bnnms_foundation_loader(tmp_path, monkeypatch):
    bundle = tmp_path / "foundation"
    bundle.mkdir()
    checkpoint = bundle / "control-5901.safetensors"
    checkpoint.touch()
    marker = object()
    monkeypatch.setattr(model_loader, "load_foundation", lambda path, *, device: marker)
    assert load_model(bundle, device="cpu") is marker
