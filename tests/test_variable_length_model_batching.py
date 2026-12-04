"""Model-level qualification for single-token variable-length KV decode."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256

import pytest
import torch
from torch import nn

from bananamilkshakes.core.bitnet import BitLinear, BitNetConfig, BitNetModel
from bananamilkshakes.core.foundation import (
    ATTENTION_ADAPTER_PROJECTIONS,
    Foundation,
    FoundationConfig,
    TokenValidationError,
    attachment_sites,
)
from bananamilkshakes.core.variable_length import VariableLengthKVState

TOLERANCE = {"foundation": 1e-5, "bitnet": 5e-2}


@pytest.fixture(scope="module", autouse=True)
def _single_threaded_cpu():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


def _foundation():
    config = FoundationConfig(
        vocab_size=31,
        max_seq_len=18,
        width=8,
        heads=2,
        layers=2,
        hidden_width=12,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(250501)
        return Foundation(config).eval()


def _pack_ternary(weights):
    values = (weights + 1).to(torch.uint8)
    rows = values.shape[0] // 4
    packed = torch.zeros((rows, values.shape[1]), dtype=torch.uint8)
    for group in range(4):
        packed |= values[group * rows : (group + 1) * rows] << (2 * group)
    return packed


def _bitnet():
    config = BitNetConfig(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=18,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(250502)
        model = BitNetModel(config).eval()
    generator = torch.Generator().manual_seed(250503)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, BitLinear):
                weights = torch.randint(
                    -1,
                    2,
                    (module.out_features, module.in_features),
                    generator=generator,
                    dtype=torch.int8,
                )
                module.weight.copy_(_pack_ternary(weights))
                module.weight_scale.fill_(0.75)
    return model


def _model(model_name):
    return _foundation() if model_name == "foundation" else _bitnet()


def _prebuilt_native_backend_names():
    """Find exact current-source cache matches without calling the build path."""
    from bananamilkshakes.core import bitnet_backend

    sources = {
        "scalar": bitnet_backend.SCALAR_SOURCE,
        "avx2": bitnet_backend.AVX2_SOURCE,
        "avx2_tiled": bitnet_backend.TILED_SOURCE,
        "avx2_int32": bitnet_backend.INT32_AVX2_SOURCE,
        "avx512_vnni": bitnet_backend.AVX512_SOURCE,
        "lut": bitnet_backend.LUT_SOURCE,
        "lut_shared": bitnet_backend.LUT_SHARED_SOURCE,
    }
    try:
        compiler = bitnet_backend._compiler()
    except RuntimeError:
        return ()
    version = subprocess.run(
        [compiler, "/Bv"] if os.name == "nt" else [compiler, "--version"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    suffix = (
        ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    )
    cached_flavors = set()
    for flavor, source in sources.items():
        content = source.read_bytes()
        if flavor in {"avx2_tiled", "avx2_int32"} or flavor.startswith(
            ("avx512", "lut")
        ):
            content += bitnet_backend.THREAD_POOL_HEADER.read_bytes()
        key = sha256(
            content
            + compiler.encode()
            + " ".join(bitnet_backend._compiler_flags(flavor)).encode()
            + version.stdout.encode(errors="replace")
            + version.stderr.encode(errors="replace")
            + flavor.encode()
            + sys.platform.encode()
            + platform.machine().encode()
        ).hexdigest()[:16]
        target = (
            bitnet_backend.ROOT
            / ".cache"
            / "native-bitnet"
            / key
            / f"bitnet_{flavor}{suffix}"
        )
        if target.is_file():
            cached_flavors.add(flavor)

    backend_flavors = {
        "packed-scalar": "scalar",
        "packed-avx2": "avx2",
        "packed-avx2-tiled": "avx2_tiled",
        "packed-avx2-threaded": "avx2_tiled",
        "packed-avx2-int32": "avx2_int32",
        "packed-avx2-int32-threaded": "avx2_int32",
        "packed-avx2-int32-reuse": "avx2_int32",
        "packed-avx2-int32-reuse-threaded": "avx2_int32",
        "packed-avx512": "avx512_vnni",
        "packed-avx512-threaded": "avx512_vnni",
        "packed-lut-scalar": "lut",
        "packed-lut-threaded": "lut",
        "packed-lut-shared": "lut_shared",
        "packed-lut-shared-threaded": "lut_shared",
        "packed-lut-preindexed": "lut_shared",
        "packed-lut-preindexed-threaded": "lut_shared",
    }
    scalar_required = {"avx2", "avx2_tiled", "avx2_int32", "avx512_vnni"}
    if "scalar" not in cached_flavors:
        cached_flavors -= scalar_required
    return tuple(
        name for name, flavor in backend_flavors.items() if flavor in cached_flavors
    )


def _prompt(model, member, length):
    return (
        torch.arange(length, dtype=torch.long).view(1, -1) * 5 + member * 7 + 1
    ) % model.config.vocab_size


def _new_states(model, lengths, *, adapters=None):
    states = []
    for member, length in enumerate(lengths):
        with torch.inference_mode():
            _logits, cache = model.forward_with_kv(
                _prompt(model, member, length), adapters=adapters
            )
            state = model._wrap_variable_length_cache(cache, adapters=adapters)
        states.append(state)
    return tuple(states)


def _cache_max_error(actual, expected):
    assert len(actual) == len(expected)
    maximum = 0.0
    for actual_layer, expected_layer in zip(actual, expected, strict=True):
        for actual_tensor, expected_tensor in zip(
            actual_layer, expected_layer, strict=True
        ):
            assert actual_tensor.shape == expected_tensor.shape
            maximum = max(
                maximum,
                float((actual_tensor.float() - expected_tensor.float()).abs().max()),
            )
    return maximum


def _assert_cache_close(actual, expected, tolerance):
    assert len(actual) == len(expected)
    for actual_layer, expected_layer in zip(actual, expected, strict=True):
        for actual_tensor, expected_tensor in zip(
            actual_layer, expected_layer, strict=True
        ):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, atol=tolerance, rtol=tolerance
            )


def _all_state_tensors(states):
    return tuple(
        tensor for state in states for layer in state.layers for tensor in layer
    )


def _assert_independent_storage(states, against=()):
    tensors = _all_state_tensors(states)
    storage_ids = [tensor.untyped_storage().data_ptr() for tensor in tensors]
    assert len(storage_ids) == len(set(storage_ids))
    against_ids = {
        tensor.untyped_storage().data_ptr()
        for state in against
        for layer in state.layers
        for tensor in layer
    }
    assert not (set(storage_ids) & against_ids)


@pytest.mark.parametrize("model_name", ("foundation", "bitnet"))
@pytest.mark.parametrize(
    ("batch_size", "lengths"),
    ((1, (4,)), (2, (2, 6)), (4, (1, 3, 5, 8))),
)
def test_variable_length_decode_matches_each_standalone_member(
    model_name, batch_size, lengths
):
    model = _model(model_name)
    tolerance = TOLERANCE[model_name]
    states = _new_states(model, lengths)
    original = tuple(
        tuple(tensor.clone() for layer in state.layers for tensor in layer)
        for state in states
    )
    tokens = torch.tensor(
        [[(13 + 3 * member) % model.config.vocab_size] for member in range(batch_size)],
        dtype=torch.long,
    )

    with torch.inference_mode():
        reference = [
            model.forward_with_kv(tokens[row : row + 1], state.layers)
            for row, state in enumerate(states)
        ]
        actual_logits, actual_states = model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
            padding_value=1e20,
        )

    assert actual_logits.shape == (batch_size, 1, model.config.vocab_size)
    assert len(actual_states) == batch_size
    assert all(isinstance(state, VariableLengthKVState) for state in actual_states)
    max_logit_error = 0.0
    max_kv_error = 0.0
    for row, (reference_logits, reference_cache) in enumerate(reference):
        actual = actual_logits[row : row + 1]
        max_logit_error = max(
            max_logit_error,
            float((actual.float() - reference_logits.float()).abs().max()),
        )
        torch.testing.assert_close(
            actual, reference_logits, atol=tolerance, rtol=tolerance
        )
        assert torch.equal(actual.argmax(dim=-1), reference_logits.argmax(dim=-1))
        _assert_cache_close(actual_states[row].layers, reference_cache, tolerance)
        max_kv_error = max(
            max_kv_error,
            _cache_max_error(actual_states[row].layers, reference_cache),
        )
        expected_length = lengths[row] + 1
        assert all(
            key.shape[0] == value.shape[0] == 1
            and key.shape[2] == value.shape[2] == expected_length
            for key, value in actual_states[row].layers
        )
    assert max_logit_error <= tolerance
    assert max_kv_error <= tolerance
    assert all(
        torch.equal(tensor, snapshot)
        for state, snapshots in zip(states, original, strict=True)
        for tensor, snapshot in zip(
            (value for layer in state.layers for value in layer),
            snapshots,
            strict=True,
        )
    )
    _assert_independent_storage(actual_states, against=states)


@pytest.mark.parametrize("model_name", ("foundation", "bitnet"))
def test_adversarial_finite_padding_does_not_change_logits_or_kv(model_name):
    model = _model(model_name)
    lengths = (2, 7, 10)
    states = _new_states(model, lengths)
    tokens = torch.tensor([[4], [9], [17]], dtype=torch.long)
    metadata = torch.tensor(lengths, dtype=torch.long)

    with torch.inference_mode():
        modest_logits, modest_states = model._forward_variable_length_decode(
            tokens, states, metadata, padding_value=-7.0
        )
        extreme_logits, extreme_states = model._forward_variable_length_decode(
            tokens, states, metadata, padding_value=-1e20
        )

    tolerance = TOLERANCE[model_name]
    torch.testing.assert_close(
        extreme_logits, modest_logits, atol=tolerance, rtol=tolerance
    )
    for actual, expected in zip(extreme_states, modest_states, strict=True):
        _assert_cache_close(actual.layers, expected.layers, tolerance)
    _assert_independent_storage(extreme_states, against=states)
    _assert_independent_storage(modest_states, against=states)


@pytest.mark.parametrize("model_name", ("foundation", "bitnet"))
def test_repeated_decode_repacking_and_changing_membership(model_name):
    model = _model(model_name)
    tolerance = TOLERANCE[model_name]
    lengths = (2, 4, 6, 8)
    states = list(_new_states(model, lengths))
    next_tokens = []
    with torch.inference_mode():
        for member, length in enumerate(lengths):
            prefill_logits, _cache = model.forward_with_kv(
                _prompt(model, member, length)
            )
            next_tokens.append(prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True))

        memberships = ((0, 1, 2, 3), (3, 1), (2, 0, 3, 1))
        for members in memberships:
            batch_states = tuple(states[index] for index in members)
            batch_tokens = torch.cat([next_tokens[index] for index in members], dim=0)
            batch_lengths = tuple(state.layers[0][0].size(2) for state in batch_states)
            expected = [
                model.forward_with_kv(next_tokens[index], states[index].layers)
                for index in members
            ]
            actual_logits, actual_states = model._forward_variable_length_decode(
                batch_tokens,
                batch_states,
                torch.tensor(batch_lengths, dtype=torch.long),
                padding_value=333.0,
            )
            _assert_independent_storage(actual_states, against=batch_states)
            for row, (expected_logits, expected_cache) in enumerate(expected):
                actual = actual_logits[row : row + 1]
                torch.testing.assert_close(
                    actual, expected_logits, atol=tolerance, rtol=tolerance
                )
                assert torch.equal(actual.argmax(-1), expected_logits.argmax(-1))
                _assert_cache_close(
                    actual_states[row].layers, expected_cache, tolerance
                )
                states[members[row]] = actual_states[row]
                next_tokens[members[row]] = expected_logits[:, -1, :].argmax(
                    dim=-1, keepdim=True
                )


@pytest.mark.parametrize("model_name", ("foundation", "bitnet"))
def test_independent_context_boundaries_and_overflow(model_name):
    model = _model(model_name)
    max_context = model.config.max_seq_len
    lengths = (max_context - 1, max_context - 2)
    states = _new_states(model, lengths)
    tokens = torch.tensor([[1], [2]], dtype=torch.long)

    with torch.inference_mode():
        _logits, grown = model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
        )
        assert [state.layers[0][0].shape[2] for state in grown] == [
            max_context,
            max_context - 1,
        ]
        with pytest.raises(TokenValidationError, match="context limit"):
            model._forward_variable_length_decode(
                tokens,
                grown,
                torch.tensor([max_context, max_context - 1], dtype=torch.long),
            )


@pytest.mark.parametrize("model_name", ("foundation", "bitnet"))
def test_rejects_invalid_tokens_lengths_states_and_padding(model_name):
    model = _model(model_name)
    states = _new_states(model, (2, 4))
    tokens = torch.tensor([[3], [5]], dtype=torch.long)
    lengths = torch.tensor([2, 4], dtype=torch.long)
    decode = model._forward_variable_length_decode

    with pytest.raises(TokenValidationError, match="one token"):
        decode(tokens.expand(2, 2), states, lengths)
    with pytest.raises(TokenValidationError, match="one token"):
        decode(torch.empty((2, 0), dtype=torch.long), states, lengths)
    with pytest.raises(TokenValidationError, match="int64"):
        decode(tokens.to(torch.int32), states, lengths)
    with pytest.raises(TokenValidationError, match="Token IDs"):
        decode(torch.tensor([[3], [model.config.vocab_size]]), states, lengths)

    with pytest.raises(TokenValidationError, match="int64 vector"):
        decode(tokens, states, lengths.to(torch.int32))
    with pytest.raises(TokenValidationError, match="int64 vector"):
        decode(tokens, states, torch.tensor([[2, 4]], dtype=torch.long))
    with pytest.raises(TokenValidationError, match="int64 vector"):
        decode(tokens, states, torch.tensor([2], dtype=torch.long))
    with pytest.raises(TokenValidationError, match="int64 vector"):
        decode(tokens, states, torch.tensor([2, 4], dtype=torch.long, device="meta"))
    with pytest.raises(TokenValidationError, match="positive logical lengths"):
        decode(tokens, states, torch.tensor([0, 4], dtype=torch.long))
    with pytest.raises(TokenValidationError, match="cache metadata"):
        decode(tokens, states, torch.tensor([3, 4], dtype=torch.long))
    with pytest.raises(TokenValidationError, match="finite number"):
        decode(tokens, states, lengths, padding_value=float("nan"))
    with pytest.raises(TokenValidationError, match="finite number"):
        decode(tokens, states, lengths, padding_value=float("inf"))
    with pytest.raises(TokenValidationError, match="finite number"):
        decode(tokens, states, lengths, padding_value=True)

    bad_architecture = (
        replace(states[0], architecture="other-architecture"),
        states[1],
    )
    with pytest.raises(TokenValidationError, match="architecture or adapter"):
        decode(tokens, bad_architecture, lengths)
    bad_config = (replace(states[0], config_signature=("wrong-config",)), states[1])
    with pytest.raises(TokenValidationError, match="architecture or adapter"):
        decode(tokens, bad_config, lengths)
    bad_layers = (replace(states[0], layers=states[0].layers[:-1]), states[1])
    with pytest.raises(TokenValidationError, match="layer count"):
        decode(tokens, bad_layers, lengths)
    bad_dtype_layer = list(states[0].layers)
    key, value = bad_dtype_layer[0]
    bad_dtype_layer[0] = (key.double(), value.double())
    bad_dtype = (replace(states[0], layers=tuple(bad_dtype_layer)), states[1])
    with pytest.raises(TokenValidationError, match="metadata"):
        decode(tokens, bad_dtype, lengths)

    with pytest.raises(TokenValidationError, match="batch member"):
        model._wrap_variable_length_cache(
            tuple(
                (
                    torch.cat((states[0].layers[layer][0], states[0].layers[layer][0])),
                    torch.cat((states[0].layers[layer][1], states[0].layers[layer][1])),
                )
                for layer in range(len(states[0].layers))
            )
        )


@pytest.mark.parametrize("model_name", ("foundation", "bitnet"))
def test_returned_member_storage_is_independent_and_does_not_alias_inputs(model_name):
    model = _model(model_name)
    lengths = (2, 5, 7, 9)
    states = _new_states(model, lengths)
    before = tuple(
        tuple(tensor.clone() for layer in state.layers for tensor in layer)
        for state in states
    )
    tokens = torch.tensor([[1], [2], [3], [4]], dtype=torch.long)

    with torch.inference_mode():
        _logits, outputs = model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
            padding_value=-999.0,
        )
        _assert_independent_storage(outputs, against=states)
        outputs[0].layers[0][0].fill_(123.0)

    assert all(
        torch.equal(tensor, snapshot)
        for state, snapshots in zip(states, before, strict=True)
        for tensor, snapshot in zip(
            (value for layer in state.layers for value in layer),
            snapshots,
            strict=True,
        )
    )
    assert not torch.equal(outputs[0].layers[0][0], outputs[1].layers[0][0])


class _ToggleAdapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.invalid_output = False

    def forward(self, inputs):
        if self.invalid_output:
            return inputs[..., :1]
        return inputs.new_zeros((*inputs.shape[:-1], self.width))


def test_foundation_adapter_branch_parity_and_identity_validation():
    model = _foundation()
    sites = attachment_sites(model.config)
    site = sites[0]
    branch = _ToggleAdapter(model.config.width)
    wrong_branch = _ToggleAdapter(model.config.width)
    adapters = {adapter_site: branch for adapter_site in sites}
    lengths = (2, 6)
    tokens = torch.tensor([[7], [19]], dtype=torch.long)
    states = _new_states(model, lengths, adapters=adapters)

    with torch.inference_mode():
        expected = [
            model.forward_with_kv(
                tokens[row : row + 1], state.layers, adapters=adapters
            )
            for row, state in enumerate(states)
        ]
        actual_logits, actual_states = model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
            adapters=adapters,
            padding_value=543.0,
        )
    for row, (expected_logits, expected_cache) in enumerate(expected):
        torch.testing.assert_close(
            actual_logits[row : row + 1],
            expected_logits,
            atol=TOLERANCE["foundation"],
            rtol=TOLERANCE["foundation"],
        )
        _assert_cache_close(
            actual_states[row].layers,
            expected_cache,
            TOLERANCE["foundation"],
        )

    with pytest.raises(TokenValidationError, match="architecture or adapter"):
        model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
            adapters={site: wrong_branch},
        )
    with pytest.raises(TokenValidationError, match="architecture or adapter"):
        model._forward_variable_length_decode(
            tokens, states, torch.tensor(lengths, dtype=torch.long)
        )
    with pytest.raises(TokenValidationError, match="Unsupported adapter"):
        model._wrap_variable_length_cache(
            states[0].layers, adapters={"blocks.99.attention.q_proj": branch}
        )
    with pytest.raises(TokenValidationError, match="must be callable"):
        model._wrap_variable_length_cache(states[0].layers, adapters={site: object()})
    branch.invalid_output = True
    with pytest.raises(ValueError, match="Invalid adapter output"):
        model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
            adapters=adapters,
        )
    branch.invalid_output = False
    assert ATTENTION_ADAPTER_PROJECTIONS[0] in site


def test_bitnet_hybrid_prefill_flag_keeps_cached_variable_decode_on_cpu(monkeypatch):
    model = _bitnet()
    lengths = (2, 5)
    states = _new_states(model, lengths)
    model._prefill_device = torch.device("cuda")
    monkeypatch.setattr(
        model,
        "_hybrid_prefill",
        lambda *args, **kwargs: pytest.fail("cached decode must not use GPU prefill"),
    )

    with torch.inference_mode():
        logits, result = model._forward_variable_length_decode(
            torch.tensor([[3], [8]], dtype=torch.long),
            states,
            torch.tensor(lengths, dtype=torch.long),
        )
    assert logits.device.type == "cpu"
    assert all(
        tensor.device.type == "cpu"
        for state in result
        for layer in state.layers
        for tensor in layer
    )
    model._prefill_device = None


def test_foundation_cache_adapter_weight_mutation_invalidates_state():
    model = _foundation()
    site = attachment_sites(model.config)[0]
    branch = nn.Linear(model.config.width, model.config.width, bias=False)
    adapters = {site: branch}
    lengths = (2, 5)
    states = _new_states(model, lengths, adapters=adapters)
    with torch.no_grad():
        branch.weight.add_(0.01)

    with pytest.raises(TokenValidationError, match="architecture or adapter"):
        model._forward_variable_length_decode(
            torch.tensor([[4], [9]], dtype=torch.long),
            states,
            torch.tensor(lengths, dtype=torch.long),
            adapters=adapters,
        )


def test_bitnet_rejects_adapters_in_variable_length_api():
    model = _bitnet()
    with torch.inference_mode():
        _logits, cache = model.forward_with_kv(torch.tensor([[1, 2]], dtype=torch.long))
    with pytest.raises(ValueError, match="does not support BNNMS adapters"):
        model._wrap_variable_length_cache(cache, adapters={})
    with pytest.raises(ValueError, match="does not support BNNMS adapters"):
        model._forward_variable_length_decode(
            torch.tensor([[3]], dtype=torch.long),
            (model._wrap_variable_length_cache(cache),),
            torch.tensor([2], dtype=torch.long),
            adapters={},
        )


@pytest.mark.parametrize("backend_name", _prebuilt_native_backend_names() or (None,))
def test_bitnet_variable_length_decode_matches_standalone_on_prebuilt_native_backend(
    backend_name,
):
    if backend_name is None:
        pytest.skip("No exact prebuilt native BitNet CPU backend is available")
    model = _bitnet()
    try:
        model.set_execution_backend(backend_name, threads=1)
    except RuntimeError as error:
        if "requires" in str(error):
            pytest.skip(str(error))
        raise

    lengths = (1, 3, 5, 8)
    states = _new_states(model, lengths)
    tokens = torch.tensor([[6], [11], [16], [21]], dtype=torch.long)
    tolerance = TOLERANCE["bitnet"]
    with torch.inference_mode():
        expected = [
            model.forward_with_kv(tokens[row : row + 1], state.layers)
            for row, state in enumerate(states)
        ]
        actual_logits, actual_states = model._forward_variable_length_decode(
            tokens,
            states,
            torch.tensor(lengths, dtype=torch.long),
            padding_value=-1234.0,
        )

    for row, (expected_logits, expected_cache) in enumerate(expected):
        torch.testing.assert_close(
            actual_logits[row : row + 1],
            expected_logits,
            atol=tolerance,
            rtol=tolerance,
        )
        assert torch.equal(
            actual_logits[row : row + 1].argmax(-1), expected_logits.argmax(-1)
        )
        _assert_cache_close(actual_states[row].layers, expected_cache, tolerance)
        assert all(
            key.shape[1] == model.config.num_key_value_heads
            and value.shape[1] == model.config.num_key_value_heads
            for key, value in actual_states[row].layers
        )
