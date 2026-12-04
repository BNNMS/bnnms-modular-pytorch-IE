"""Behavioral isolation tests for sessions sharing a synthetic base model."""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import asdict
from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file

from bananamilkshakes.core.foundation import ARCHITECTURE, Foundation, FoundationConfig
from bananamilkshakes.core.foundation_checkpoint import state_fingerprint
from bananamilkshakes.runtime.inference import (
    CacheState,
    InferenceSession,
    SessionState,
)


def _synthetic_foundation_and_adapters(tmp_path):
    config = FoundationConfig(
        vocab_size=31,
        max_seq_len=24,
        width=8,
        heads=2,
        layers=2,
        hidden_width=12,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31001)
        model = Foundation(config)
    model.eval()
    base_digest = state_fingerprint(model.state_dict())
    tokenizer = tmp_path / "synthetic-tokenizer.json"
    tokenizer.write_text('{"fixture":"synthetic-v1"}', encoding="utf-8")
    tokenizer_digest = sha256(tokenizer.read_bytes()).hexdigest()
    site = "blocks.0.attention.q_proj"
    parameter_shapes = {
        f"{site}.A.weight": [2, config.width],
        f"{site}.B.weight": [config.width, 2],
    }
    adapter_paths = {}
    for name, first_output, sign in (
        ("synthetic-lora-a", 0, 1.0),
        ("synthetic-lora-b", 3, -1.0),
    ):
        a = torch.zeros((2, config.width), dtype=torch.float32)
        a[0, 0] = 1.0
        a[1, 1] = 1.0
        b = torch.zeros((config.width, 2), dtype=torch.float32)
        b[first_output, 0] = 16.0 * sign
        b[(first_output + 1) % config.width, 1] = 8.0 * sign
        weights = {f"{site}.A.weight": a, f"{site}.B.weight": b}
        directory = tmp_path / name
        directory.mkdir()
        weight_path = directory / "adapter.safetensors"
        save_file(weights, weight_path)
        manifest = {
            "schema_version": 1,
            "module_id": name,
            "module_version": 1,
            "module_type": "lora",
            "architecture": {"id": ARCHITECTURE, "config": asdict(config)},
            "base_sha256": base_digest,
            "tokenizer_sha256": tokenizer_digest,
            "hook_contract_version": 1,
            "weights": {
                "path": weight_path.name,
                "sha256": sha256(weight_path.read_bytes()).hexdigest(),
                "format": "safetensors",
                "dtype": "float32",
            },
            "hyperparameters": {"rank": 2, "alpha": 2.0},
            "sites": [
                {"id": site, "input_dim": config.width, "output_dim": config.width}
            ],
            "parameters": parameter_shapes,
            "execution": "single-active",
            "cache_policy": "invalidate-on-active-change",
        }
        manifest_path = directory / "module.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        adapter_paths[name] = manifest_path
    return model, tokenizer, adapter_paths, base_digest


def _install(session, path, *, attach=True):
    info = session.load_adapter(path)
    if attach:
        session.attach_adapter(info.name)
        session.activate_adapter()
    return info


def _interleaved_generate(session_a, prompt_a, session_b, prompt_b, steps):
    stream_a = session_a.generate_stream(prompt_a, steps)
    stream_b = session_b.generate_stream(prompt_b, steps)
    tokens_a, tokens_b = [], []
    try:
        for _ in range(steps):
            tokens_a.append(next(stream_a))
            tokens_b.append(next(stream_b))
        with pytest.raises(StopIteration):
            next(stream_a)
        with pytest.raises(StopIteration):
            next(stream_b)
    finally:
        stream_a.close()
        stream_b.close()
    return (
        torch.cat((prompt_a, *tokens_a), dim=1),
        torch.cat((prompt_b, *tokens_b), dim=1),
    )


def test_shared_model_sessions_isolate_prompts_adapters_generation_reset_and_close(
    tmp_path,
):
    model, tokenizer, adapters, base_before = _synthetic_foundation_and_adapters(
        tmp_path
    )
    prompt_a = torch.tensor([[1, 2, 3]])
    prompt_b = torch.tensor([[5, 6, 7, 8]])
    probe = torch.tensor([[9, 10, 11]])

    session_a = InferenceSession(model, tokenizer_path=tokenizer)
    session_b = InferenceSession(model, tokenizer_path=tokenizer)
    isolated_a = InferenceSession(model, tokenizer_path=tokenizer)
    isolated_b = InferenceSession(model, tokenizer_path=tokenizer)
    try:
        info_a = _install(session_a, adapters["synthetic-lora-a"], attach=False)
        info_b_for_a = _install(session_a, adapters["synthetic-lora-b"], attach=False)
        info_b = _install(session_b, adapters["synthetic-lora-b"])
        _install(isolated_a, adapters["synthetic-lora-a"])
        _install(isolated_b, adapters["synthetic-lora-b"])
        session_a.attach_adapter(info_a.name)
        session_a.activate_adapter()

        assert session_a._model is session_b._model is model
        assert session_a.state.active_adapter == "synthetic-lora-a"
        assert session_b.state.active_adapter == info_b.name
        logits_a = session_a.forward(probe)
        logits_b = session_b.forward(probe)
        assert not torch.equal(logits_a, logits_b)

        expected_a = isolated_a.generate(prompt_a, 3)
        expected_b = isolated_b.generate(prompt_b, 3)
        actual_a, actual_b = _interleaved_generate(
            session_a, prompt_a, session_b, prompt_b, 3
        )
        assert torch.equal(actual_a, expected_a)
        assert torch.equal(actual_b, expected_b)
        assert session_a.cached_length == prompt_a.size(1) + 3
        assert session_b.cached_length == prompt_b.size(1) + 3
        assert session_a._cache is not session_b._cache

        session_a.activate_adapter(info_b_for_a.name)
        assert session_a.state.cache_state is CacheState.INVALIDATED
        assert session_b.state == SessionState(
            CacheState.READY, prompt_b.size(1) + 3, info_b.name
        )
        assert torch.equal(session_b.forward(probe), logits_b)
        session_a.activate_adapter(info_a.name)
        assert torch.equal(session_a.generate(prompt_a, 3), expected_a)

        session_a.reset()
        assert session_a.state == SessionState(CacheState.EMPTY, 0, info_a.name)
        assert session_b.state == SessionState(
            CacheState.READY, prompt_b.size(1) + 3, info_b.name
        )
        session_a.close()
        assert session_a.state.cache_state is CacheState.CLOSED
        assert session_b.state.cache_state is CacheState.READY
        assert torch.equal(session_b.forward(probe), logits_b)
        assert state_fingerprint(model.state_dict()) == base_before
    finally:
        session_a.close()
        session_b.close()
        isolated_a.close()
        isolated_b.close()


def test_failure_and_recovery_in_one_shared_model_session_does_not_poison_another(
    tmp_path,
):
    model, tokenizer, adapters, _base_digest = _synthetic_foundation_and_adapters(
        tmp_path
    )
    prompt_a = torch.tensor([[1, 3, 5]])
    prompt_b = torch.tensor([[2, 4, 6, 8]])
    session_a = InferenceSession(model, tokenizer_path=tokenizer)
    session_b = InferenceSession(model, tokenizer_path=tokenizer)
    isolated_a = InferenceSession(model, tokenizer_path=tokenizer)
    isolated_b = InferenceSession(model, tokenizer_path=tokenizer)
    failing = ContextVar("fail_this_session_forward", default=False)
    try:
        _install(session_a, adapters["synthetic-lora-a"])
        _install(session_b, adapters["synthetic-lora-b"])
        _install(isolated_a, adapters["synthetic-lora-a"])
        _install(isolated_b, adapters["synthetic-lora-b"])
        expected_a = isolated_a.prefill(prompt_a)
        expected_b = isolated_b.prefill(prompt_b)
        session_b.prefill(prompt_b)
        assert session_b.state.cached_length == prompt_b.size(1)

        def fail_only_when_selected(_module, _inputs):
            if failing.get():
                raise RuntimeError("synthetic session-local failure")

        with model.blocks[-1].register_forward_pre_hook(fail_only_when_selected):
            token_a = failing.set(True)
            try:
                with pytest.raises(
                    RuntimeError, match="synthetic session-local failure"
                ):
                    session_a.prefill(prompt_a)
            finally:
                failing.reset(token_a)
            assert session_a.state.cache_state is CacheState.INVALIDATED
            assert session_b.state == SessionState(
                CacheState.READY, prompt_b.size(1), "synthetic-lora-b"
            )
            next_b = expected_b[:, -1, :].argmax(dim=-1, keepdim=True)
            assert torch.equal(session_b.decode(next_b), isolated_b.decode(next_b))

        recovered_a = session_a.prefill(prompt_a)
        assert torch.equal(recovered_a, expected_a)
        assert session_a.state == SessionState(
            CacheState.READY, prompt_a.size(1), "synthetic-lora-a"
        )
        assert session_b.state.cache_state is CacheState.READY
    finally:
        session_a.close()
        session_b.close()
        isolated_a.close()
        isolated_b.close()
