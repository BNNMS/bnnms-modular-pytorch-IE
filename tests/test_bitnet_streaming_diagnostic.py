import json
import sys
from dataclasses import asdict

import torch
from benchmark_bitnet_streaming import (
    PROFILE_KEYS,
    _synthetic_modules,
    main,
    projection_descriptors,
    scope_indices,
)

from bananamilkshakes.core.bitnet import (
    BitLinear,
    BitNetConfig,
    validate_packed_ternary_weights,
)
from bananamilkshakes.core.bitnet_backend import resolve_backend


def _tiny_config():
    return BitNetConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
    )


def test_projection_streaming_order_and_working_set_descriptors():
    specs = projection_descriptors(_tiny_config())
    assert len(specs) == 14
    assert [item["name"].split(".")[-1] for item in specs[:7]] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert [(item["in_features"], item["out_features"]) for item in specs[:7]] == [
        (8, 8),
        (8, 4),
        (8, 4),
        (8, 8),
        (8, 12),
        (8, 12),
        (12, 8),
    ]
    assert (
        sum(item["packed_weight_bytes"] for item in specs)
        == sum(item["packed_weight_bytes"] for item in specs[:7]) * 2
    )
    assert list(scope_indices("single_projection", len(specs))) == [0]
    assert len(scope_indices("layer_projection_set", len(specs))) == 7
    assert len(scope_indices("full_model", len(specs))) == 14


def test_synthetic_streaming_allocates_independent_valid_deterministic_weights():
    specs = projection_descriptors(_tiny_config())
    modules, activations = _synthetic_modules(specs, seed=412)
    modules_again, activations_again = _synthetic_modules(specs, seed=412)
    pointers = [module.weight.data_ptr() for module in modules]
    assert len(set(pointers)) == len(pointers)
    assert all(
        torch.equal(left.weight, right.weight)
        for left, right in zip(modules, modules_again, strict=True)
    )
    assert all(
        torch.equal(left, right)
        for left, right in zip(activations, activations_again, strict=True)
    )
    assert all(
        validate_packed_ternary_weights(module.weight) is None for module in modules
    )


def test_streaming_cli_json_stdout_is_clean_and_debug_stays_on_stderr(
    tmp_path, monkeypatch, capsys
):
    model_path = tmp_path / "tiny-model"
    model_path.mkdir()
    config = asdict(_tiny_config())
    config.update(
        {
            "architectures": ["BitNetForCausalLM"],
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "bitnet",
                "linear_class": "autobitlinear",
                "quantization_mode": "offline",
            },
        }
    )
    (model_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    output_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_bitnet_streaming.py",
            "--mode",
            "synthetic",
            "--model",
            str(model_path),
            "--output",
            str(output_path),
            "--rows",
            "1",
            "--threads",
            "1",
            "--backend",
            "packed-avx2-int32-threaded",
            "--scopes",
            "single_projection",
            "--repeats",
            "1",
            "--no-profile-probe",
            "--debug",
            "--json",
        ],
    )

    main()

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    file_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert stdout_report["identity"] == file_report["identity"]
    assert stdout_report["status"] == "completed"
    assert stdout_report["configuration"]["backend"] == "packed-avx2-int32-threaded"
    assert "[Streaming] completed: 1/1 cases" in captured.err
    assert '"source_fingerprints"' in captured.err


def test_packed_profile_attribution_is_opt_in_and_preserves_output():
    module = BitLinear(16, 8)
    generator = torch.Generator().manual_seed(54)
    module.weight.zero_()
    for group in range(4):
        codes = torch.randint(
            0, 3, module.weight.shape, dtype=torch.uint8, generator=generator
        )
        module.weight.bitwise_or_(codes << (2 * group))
    module.execution_backend = resolve_backend("packed-avx2-threaded")
    module.execution_backend.thread_count = 1
    inputs = torch.randn(3, 16, dtype=torch.bfloat16, generator=generator)
    with torch.inference_mode():
        expected = module(inputs)
        profile = dict.fromkeys(PROFILE_KEYS, 0.0)
        assert {
            "attention_seconds",
            "feed_forward_seconds",
            "kv_cache_concat_seconds",
        } <= profile.keys()
        module.profile_timings = profile
        actual = module(inputs)
    assert torch.equal(expected, actual)
    assert profile["packed_backend_linear_wall_seconds"] > 0
    assert profile["activation_quantization_seconds"] >= 0
    assert profile["activation_conversion_preparation_seconds"] >= 0
    assert profile["packed_weight_validation_bytes_scanned"] == module.weight.numel()
    assert profile["output_allocation_bytes"] == 3 * module.out_features * 8
    assert all(value >= 0 for value in profile.values())
