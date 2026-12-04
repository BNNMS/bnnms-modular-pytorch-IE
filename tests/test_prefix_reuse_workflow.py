"""Deterministic end-to-end workflows through public model/cache/codec APIs."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from benchmark_prefix_cache import (
    BITNET_ARCHITECTURE,
    LoadedModel,
    _build_bitnet_fixture,
    _snapshot_identity,
    coding_agent_prefix,
    coding_agent_suffix,
    run_agent_workload,
    run_prefix_reuse_request,
)
from torch import nn

from bananamilkshakes.core.foundation import (
    ARCHITECTURE as FOUNDATION_ARCHITECTURE,
)
from bananamilkshakes.core.foundation import (
    Foundation,
    FoundationConfig,
    TokenValidationError,
    attachment_sites,
)
from bananamilkshakes.runtime.prefix_cache import (
    InsertResult,
    MemoryBudget,
    MemoryUsage,
    PrefixCache,
)

TOLERANCES = {FOUNDATION_ARCHITECTURE: 1e-5, BITNET_ARCHITECTURE: 5e-2}


def _foundation_stack():
    config = FoundationConfig(
        vocab_size=31,
        max_seq_len=16,
        width=8,
        heads=2,
        layers=2,
        hidden_width=12,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(280301)
        model = Foundation(config).eval()
    loaded = LoadedModel(
        "workflow-foundation-fixture",
        FOUNDATION_ARCHITECTURE,
        "foundation-workflow-r1",
        "synthetic-foundation-fixture",
        model,
    )
    identity, codec = _snapshot_identity(
        loaded, security_namespace="workflow-project-A"
    )
    return loaded, identity, codec


def _bitnet_stack():
    loaded = _build_bitnet_fixture()
    identity, codec = _snapshot_identity(
        loaded, security_namespace="workflow-project-A"
    )
    return loaded, identity, codec


def _stack(architecture):
    if architecture == FOUNDATION_ARCHITECTURE:
        return _foundation_stack()
    return _bitnet_stack()


def _full_reference(model, tokens, adapter_branches=None):
    with torch.inference_mode():
        return model.forward_with_kv(tokens, adapters=adapter_branches)


def _assert_suffix_matches(outcome, full_logits, full_cache, prefix_length, atol):
    if outcome.mode == "exact":
        expected_logits = full_logits[:, -1:, :]
    elif outcome.mode == "partial":
        expected_logits = full_logits[:, prefix_length:, :]
    else:
        expected_logits = full_logits
    torch.testing.assert_close(outcome.logits, expected_logits, atol=atol, rtol=atol)
    for actual_layer, expected_layer in zip(
        outcome.state.layers, full_cache, strict=True
    ):
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=atol, rtol=atol)
    expected_token = int(full_logits[:, -1:, :].argmax(dim=-1).item())
    assert outcome.first_token_id == expected_token


@pytest.mark.parametrize(
    "architecture",
    [FOUNDATION_ARCHITECTURE, BITNET_ARCHITECTURE],
)
def test_exact_and_partial_prefix_reuse_matches_cold_prefill(architecture):
    loaded, identity, codec = _stack(architecture)
    model = loaded.model
    prefix_length, suffix_length = 3, 4
    prefix = coding_agent_prefix(model.config.vocab_size, prefix_length)
    suffix = coding_agent_suffix(
        model.config.vocab_size,
        suffix_length,
        agent="agent-A",
        turn=1,
        request="edit-module",
    )
    prompt = torch.cat((prefix, suffix), dim=1)
    budget = MemoryBudget(32 * 1024 * 1024, 0)
    cache = PrefixCache(budget)

    seed = run_prefix_reuse_request(model, architecture, identity, codec, cache, prefix)
    assert seed.mode == "miss"
    with torch.inference_mode():
        full_logits, full_cache = model.forward_with_kv(prompt)
    partial = run_prefix_reuse_request(
        model, architecture, identity, codec, cache, prompt
    )
    assert partial.mode == "partial"
    assert partial.matched_tokens == prefix_length
    assert partial.processed_suffix_tokens == suffix_length
    _assert_suffix_matches(
        partial,
        full_logits,
        full_cache,
        prefix_length,
        TOLERANCES[architecture],
    )

    exact = run_prefix_reuse_request(
        model, architecture, identity, codec, cache, prompt
    )
    assert exact.mode == "exact"
    assert exact.matched_tokens == prompt.size(1)
    assert exact.processed_suffix_tokens == 0
    _assert_suffix_matches(
        exact,
        full_logits,
        full_cache,
        prompt.size(1),
        TOLERANCES[architecture],
    )
    assert cache.statistics().exact_prefix_hits == 1
    assert cache.statistics().partial_prefix_hits == 1
    cache.close()


def test_divergent_consumers_and_growing_multiturn_reuse_are_isolated():
    loaded, identity, codec = _foundation_stack()
    model = loaded.model
    prefix = coding_agent_prefix(model.config.vocab_size, 3)
    suffix_a = coding_agent_suffix(
        model.config.vocab_size, 3, agent="agent-A", turn=1, request="task-A"
    )
    suffix_b = coding_agent_suffix(
        model.config.vocab_size, 3, agent="agent-B", turn=1, request="task-B"
    )
    if suffix_a[0, 0] == suffix_b[0, 0]:
        suffix_b[0, 0] = (suffix_b[0, 0] + 1) % model.config.vocab_size
    prompt_a = torch.cat((prefix, suffix_a), dim=1)
    prompt_b = torch.cat((prefix, suffix_b), dim=1)
    cache = PrefixCache(MemoryBudget(16 * 1024 * 1024, 0))
    run_prefix_reuse_request(model, loaded.architecture, identity, codec, cache, prefix)

    full_a_logits, full_a_cache = _full_reference(model, prompt_a)
    full_b_logits, full_b_cache = _full_reference(model, prompt_b)
    first = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, prompt_a
    )
    second = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, prompt_b
    )
    assert first.mode == second.mode == "partial"
    assert first.matched_tokens == second.matched_tokens == prefix.size(1)
    _assert_suffix_matches(first, full_a_logits, full_a_cache, prefix.size(1), 1e-5)
    _assert_suffix_matches(second, full_b_logits, full_b_cache, prefix.size(1), 1e-5)

    # Mutating one consumer's state cannot alter the stored A prefix snapshot.
    with torch.inference_mode():
        first.state.layers[0][0].add_(1)
    exact_a = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, prompt_a
    )
    assert exact_a.mode == "exact"
    torch.testing.assert_close(
        exact_a.logits, full_a_logits[:, -1:, :], atol=1e-5, rtol=1e-5
    )

    suffix_turn2 = coding_agent_suffix(
        model.config.vocab_size, 2, agent="agent-A", turn=2, request="follow-up"
    )
    prompt_turn2 = torch.cat((prompt_a, suffix_turn2), dim=1)
    full_turn2_logits, full_turn2_cache = _full_reference(model, prompt_turn2)
    turn2 = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, prompt_turn2
    )
    assert turn2.mode == "partial"
    assert turn2.matched_tokens == prompt_a.size(1)
    assert turn2.processed_suffix_tokens == suffix_turn2.size(1)
    _assert_suffix_matches(
        turn2, full_turn2_logits, full_turn2_cache, prompt_a.size(1), 1e-5
    )
    cache.close()


def test_cache_miss_namespace_and_revision_isolation_use_cold_fallback():
    loaded, identity, codec = _foundation_stack()
    model = loaded.model
    prefix = coding_agent_prefix(model.config.vocab_size, 3)
    suffix = coding_agent_suffix(
        model.config.vocab_size, 2, agent="agent-A", turn=1, request="shared"
    )
    prompt = torch.cat((prefix, suffix), dim=1)
    cache = PrefixCache(MemoryBudget(16 * 1024 * 1024, 0))
    seed = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, prefix
    )
    assert seed.mode == "miss"

    unrelated = coding_agent_prefix(
        model.config.vocab_size, prompt.size(1), project="unrelated-project"
    )
    if unrelated[0, 0] == prefix[0, 0]:
        unrelated[0, 0] = (unrelated[0, 0] + 1) % model.config.vocab_size
    miss = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, unrelated
    )
    assert miss.mode == "miss"

    other_identity, other_codec = _snapshot_identity(
        loaded, security_namespace="workflow-project-B"
    )
    isolated = run_prefix_reuse_request(
        model, loaded.architecture, other_identity, other_codec, cache, prompt
    )
    assert isolated.mode == "miss"

    other_model_revision = replace(identity, model_revision="new-model-revision")
    revision_codec = _snapshot_identity(
        LoadedModel(
            loaded.name,
            loaded.architecture,
            "new-model-revision",
            loaded.source,
            loaded.model,
        ),
        security_namespace=identity.security_namespace,
    )[1]
    revised = run_prefix_reuse_request(
        model,
        loaded.architecture,
        other_model_revision,
        revision_codec,
        cache,
        prompt,
    )
    assert revised.mode == "miss"
    cache.close()


def test_adapter_identity_isolation_uses_real_adapter_modified_state():
    loaded, _base_identity, _base_codec = _foundation_stack()
    model = loaded.model
    generator = torch.Generator().manual_seed(280501)
    adapters = []
    for _ in range(2):
        branches = {}
        for site in attachment_sites(model.config):
            branch = nn.Linear(model.config.width, model.config.width, bias=False)
            with torch.no_grad():
                branch.weight.normal_(generator=generator, std=0.02)
            branches[site] = branch
        adapters.append(branches)

    identity_a, codec_a = _snapshot_identity(
        loaded,
        security_namespace="adapter-project",
        adapter_identity="adapter-A",
        adapter_revision="adapter-r1",
    )
    identity_b, codec_b = _snapshot_identity(
        loaded,
        security_namespace="adapter-project",
        adapter_identity="adapter-B",
        adapter_revision="adapter-r1",
    )
    prefix = coding_agent_prefix(model.config.vocab_size, 3)
    suffix = coding_agent_suffix(
        model.config.vocab_size, 2, agent="agent", turn=1, request="adapter-task"
    )
    prompt = torch.cat((prefix, suffix), dim=1)
    cache = PrefixCache(MemoryBudget(16 * 1024 * 1024, 0))
    seeded = run_prefix_reuse_request(
        model,
        loaded.architecture,
        identity_a,
        codec_a,
        cache,
        prefix,
        adapter_branches=adapters[0],
    )
    assert seeded.mode == "miss"
    other_adapter = run_prefix_reuse_request(
        model,
        loaded.architecture,
        identity_b,
        codec_b,
        cache,
        prompt,
        adapter_branches=adapters[1],
    )
    assert other_adapter.mode == "miss"
    with torch.inference_mode():
        reference_logits, reference_cache = model.forward_with_kv(
            prompt, adapters=adapters[1]
        )
    torch.testing.assert_close(
        other_adapter.logits, reference_logits, atol=1e-5, rtol=1e-5
    )
    for actual_layer, expected_layer in zip(
        other_adapter.state.layers, reference_cache, strict=True
    ):
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    cache.close()


def test_exact_longest_prefix_eviction_fallback_and_invalidation_workflow():
    loaded, identity, codec = _foundation_stack()
    model = loaded.model
    short_prefix = coding_agent_prefix(model.config.vocab_size, 2)
    long_prefix = coding_agent_prefix(model.config.vocab_size, 4)
    extension = coding_agent_suffix(
        model.config.vocab_size, 2, agent="agent", turn=1, request="longest"
    )
    prompt = torch.cat((long_prefix, extension), dim=1)

    cache = PrefixCache(MemoryBudget(16 * 1024 * 1024, 0))
    short_seed = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, short_prefix
    )
    long_seed = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, cache, long_prefix
    )
    assert short_seed.mode == "miss"
    assert long_seed.mode == "partial"
    assert long_seed.matched_tokens == short_prefix.size(1)
    longest = cache.lookup(identity, prompt[0].tolist())
    assert longest is not None and longest.prefix_length == long_prefix.size(1)
    longest.close()

    # Use a one-snapshot budget to force eviction only after the lease releases.
    one_snapshot_bytes = codec.reservation_bytes(short_seed.state)
    pressured = PrefixCache(
        MemoryBudget(one_snapshot_bytes.cpu_bytes, one_snapshot_bytes.gpu_bytes)
    )
    assert pressured.insert(identity, short_prefix[0].tolist(), short_seed.state, codec)
    unrelated_prefix = coding_agent_prefix(
        model.config.vocab_size, short_prefix.size(1), project="pressure-other"
    )
    if unrelated_prefix[0, 0] == short_prefix[0, 0]:
        unrelated_prefix[0, 0] = (unrelated_prefix[0, 0] + 1) % model.config.vocab_size
    active = pressured.lookup(identity, short_prefix[0].tolist())
    assert active is not None
    unrelated_under_pressure = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, pressured, unrelated_prefix
    )
    assert unrelated_under_pressure.mode == "miss"
    assert unrelated_under_pressure.insert_result is InsertResult.REJECTED_CAPACITY
    active.close()
    assert (
        pressured.insert(
            identity,
            unrelated_prefix[0].tolist(),
            unrelated_under_pressure.state,
            codec,
        )
        is InsertResult.INSERTED
    )
    assert pressured.lookup(identity, short_prefix[0].tolist()) is None
    cold = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, pressured, short_prefix
    )
    assert cold.mode == "miss"

    assert pressured.invalidate_residency(identity.residency_id) >= 1
    invalidated = run_prefix_reuse_request(
        model, loaded.architecture, identity, codec, pressured, long_prefix
    )
    assert invalidated.mode == "miss"
    pressured.close()
    cache.close()


def test_context_limit_rejects_overflow_without_private_session_access():
    loaded, identity, codec = _foundation_stack()
    model = loaded.model
    cache = PrefixCache(MemoryBudget(16 * 1024 * 1024, 0))
    too_long = coding_agent_prefix(
        model.config.vocab_size, model.config.max_seq_len + 1
    )
    with pytest.raises(TokenValidationError):
        run_prefix_reuse_request(
            model, loaded.architecture, identity, codec, cache, too_long
        )
    assert cache.statistics().resident_entries == 0
    assert cache.statistics().resident_bytes == MemoryUsage()


def test_synthetic_agent_workload_exercises_exact_partial_and_miss_paths():
    loaded, identity, codec = _foundation_stack()
    cache = PrefixCache(MemoryBudget(32 * 1024 * 1024, 0))
    result = run_agent_workload(
        loaded.model,
        loaded.architecture,
        identity,
        codec,
        cache,
        prefix_length=3,
        suffix_length=2,
        agents=2,
    )
    modes = [event["mode"] for event in result["events"]]
    assert modes == ["miss", "partial", "partial", "exact", "partial", "miss"]
    assert result["hits"] == 4
    assert result["misses"] == 2
    assert result["exact_prefix_hits"] == 1
    assert result["partial_prefix_hits"] == 3
    assert result["hit_rate"] == 4 / 6
    assert result["all_greedy_tokens_match"]
    assert result["max_logit_absolute_error"] <= 1e-5
    assert result["max_kv_absolute_error"] <= 1e-5
    cache.close()
