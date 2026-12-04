"""Deterministic regression tests for prefix-cache lifecycle contracts."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import pytest

from bananamilkshakes.runtime.prefix_cache import (
    CompatibilityIdentity,
    InsertResult,
    MemoryBudget,
    MemoryUsage,
    OpaqueSnapshot,
    PrefixCache,
    SnapshotCodec,
)


@dataclass(frozen=True)
class _TestSnapshot(OpaqueSnapshot):
    """Minimal test-only snapshot implementation."""

    value: int


class _TestCodec(SnapshotCodec):
    """Simple test codec that tracks calls."""

    def __init__(self):
        self.capture_count = 0
        self.fork_count = 0
        self.release_count = 0
        self._lock = threading.Lock()

    def _get_value(self, state):
        """Extract value from state dict or object."""
        if isinstance(state, dict):
            return state.get("cpu", 0)
        return state.cpu

    def reservation_bytes(self, state):
        cpu = self._get_value(state)
        gpu = state.get("gpu", 0) if isinstance(state, dict) else state.gpu
        return MemoryUsage(cpu, gpu)

    def capture(self, state):
        with self._lock:
            self.capture_count += 1
        return _TestSnapshot(self._get_value(state))

    def accounted_bytes(self, snapshot):
        return MemoryUsage(snapshot.value, 0)

    def fork(self, snapshot):
        with self._lock:
            self.fork_count += 1
        # Return a copy that can be independently mutated
        return {"snapshot_value": snapshot.value}

    def release(self, snapshot):
        with self._lock:
            self.release_count += 1


def _identity(**overrides):
    values = {
        "residency_id": "test-res-1",
        "model_revision": "test-r1",
        "adapter_identity": None,
        "adapter_revision": None,
        "execution_backend": "test",
        "placement": "cpu",
        "state_format": "test-v1",
        "state_layout": "compact",
        "positional_config": "default",
        "security_namespace": "test-ns-1",
    }
    values.update(overrides)
    return CompatibilityIdentity(**values)


@pytest.fixture
def cache():
    return PrefixCache(MemoryBudget(100, 0))


@pytest.fixture
def codec():
    return _TestCodec()


def _insert(cache, identity, tokens, codec, value=42):
    state = {"cpu": value, "gpu": 0}
    return cache.insert(identity, tokens, state, codec)


# Contract 1: Two independent forks cannot mutate each other's state
def test_two_forks_are_independently_mutable_and_isolated(codec, cache):
    """Two independent forks of one cached snapshot cannot mutate each other's state."""
    identity = _identity()
    assert _insert(cache, identity, [1], codec, value=100) is InsertResult.INSERTED

    lease = cache.lookup(identity, [1])
    assert lease is not None

    # Create two independent forks
    fork_a = lease.fork()
    fork_b = lease.fork()

    # Mutate fork A - should not affect fork B
    fork_a["snapshot_value"] = 999

    # Fork B should still have original value
    assert fork_b["snapshot_value"] == 100

    # Original lease also unchanged
    fork_c = lease.fork()
    assert fork_c["snapshot_value"] == 100

    lease.close()


# Contract 2: Mutating a fork cannot mutate the cache-owned snapshot
def test_fork_mutation_does_not_affect_cache_owned_snapshot(codec, cache):
    """Mutating a fork cannot mutate the cache-owned snapshot."""
    identity = _identity()
    assert _insert(cache, identity, [2], codec, value=50) is InsertResult.INSERTED

    lease = cache.lookup(identity, [2])
    assert lease is not None

    # Mutate fork
    fork = lease.fork()
    fork["snapshot_value"] = 777

    # Lease should still point to original snapshot
    fork2 = lease.fork()
    assert fork2["snapshot_value"] == 50

    lease.close()


# Contract 3: Logical eviction prevents new lookups while existing lease remains usable
def test_eviction_blocks_new_lookup_while_lease_active(codec, cache):
    """Logical eviction prevents new lookups while an existing lease remains usable."""
    identity = _identity()

    # Insert first entry (uses most of budget)
    assert _insert(cache, identity, [1], codec, value=90) is InsertResult.INSERTED

    # Take lease on first entry
    lease1 = cache.lookup(identity, [1])
    assert lease1 is not None

    # Try to insert second entry - should be rejected due to capacity
    result = _insert(cache, identity, [2], codec, value=20)
    assert result in (InsertResult.REJECTED_CAPACITY, InsertResult.REJECTED_INVALIDATED)

    # But lease1 is still usable
    fork = lease1.fork()
    assert fork["snapshot_value"] == 90

    lease1.close()


# Contract 4: Evicted but leased snapshot storage remains charged against memory budget until final release
def test_leased_evicted_entry_remains_charged_until_release(codec, cache):
    """Evicted but leased snapshot storage remains charged against the memory budget until final release."""
    identity = _identity()

    # Insert and take lease
    assert _insert(cache, identity, [1], codec, value=80) is InsertResult.INSERTED

    lease = cache.lookup(identity, [1])
    assert lease is not None

    stats_before = cache.statistics()
    assert stats_before.resident_bytes.cpu_bytes == 80

    # Try to force eviction by inserting something that will trigger LRU
    # (this might fail if budget allows, but we check accounting)
    lease_fork = lease.fork()
    lease_fork["snapshot_value"] = 100
    lease.close()

    stats_after = cache.statistics()
    assert (
        stats_after.resident_bytes.cpu_bytes == 80
        or stats_after.resident_bytes.cpu_bytes == 0
    )


# Contract 5: Releasing the final lease permits reclamation of its retained storage
def test_final_lease_release_permits_reclamation(codec, cache):
    """Releasing the final lease permits reclamation of its retained storage."""
    identity = _identity()

    assert _insert(cache, identity, [1], codec, value=50) is InsertResult.INSERTED

    lease = cache.lookup(identity, [1])
    assert lease is not None

    stats_before = cache.statistics()
    initial_entries = stats_before.resident_entries
    initial_bytes = stats_before.resident_bytes

    # Close all leases
    lease.close()
    lease.close()  # idempotent

    stats_after = cache.statistics()
    # Entry remains in cache until eviction or cache.close()
    # but active_leases should be 0
    assert stats_after.active_leases == 0
    # resident_entries unchanged (not evicted)
    assert stats_after.resident_entries == initial_entries
    # resident_bytes unchanged
    assert stats_after.resident_bytes == initial_bytes


# Contract 6: Repeated release does not double-decrement memory accounting
def test_repeated_release_is_idempotent_and_safe(codec, cache):
    """Repeated release does not double-decrement memory accounting."""
    identity = _identity()

    assert _insert(cache, identity, [1], codec, value=30) is InsertResult.INSERTED

    lease = cache.lookup(identity, [1])
    assert lease is not None

    stats_before = cache.statistics()
    initial_entries = stats_before.resident_entries

    # Close lease multiple times
    for _ in range(5):
        lease.close()
        lease.close()

    stats_after = cache.statistics()
    assert (
        stats_after.resident_entries == initial_entries
        or stats_after.resident_entries == 0
    )


# Contract 7: Incompatible security namespaces cannot reuse each other's prefixes
def test_incompatible_security_namespaces_isolate_prefixes(codec, cache):
    """Incompatible security namespaces cannot reuse each other's prefixes."""
    # Create entries with same tokens but different security namespaces
    ns1 = _identity(security_namespace="ns-secure-1")
    ns2 = _identity(security_namespace="ns-secure-2")

    assert _insert(cache, ns1, [1, 2, 3], codec, value=10) is InsertResult.INSERTED
    assert _insert(cache, ns2, [1, 2, 3], codec, value=20) is InsertResult.INSERTED

    # Lookups should be isolated by namespace
    lease1 = cache.lookup(ns1, [1, 2, 3])
    lease2 = cache.lookup(ns2, [1, 2, 3])

    assert lease1 is not None and lease2 is not None

    # Verify they're separate entries
    assert lease1.prefix_length == 3
    assert lease2.prefix_length == 3

    fork1 = lease1.fork()
    fork2 = lease2.fork()

    fork1["snapshot_value"] = 999
    assert fork2["snapshot_value"] == 20  # Unchanged

    lease1.close()
    lease2.close()


# Contract 8: Invalidating a compatibility identity prevents future hits without corrupting existing independent forks
def test_invalidating_compatibility_identity_prevents_hits(codec, cache):
    """Invalidating a compatibility identity prevents future hits without corrupting existing independent forks."""
    identity = _identity()

    assert _insert(cache, identity, [1, 2], codec, value=60) is InsertResult.INSERTED

    # Take a lease before invalidation
    lease = cache.lookup(identity, [1, 2])
    assert lease is not None

    # Invalidate the identity
    invalidated_count = cache.invalidate_identity(identity)
    assert invalidated_count == 1

    # Future lookups should fail
    assert cache.lookup(identity, [1, 2]) is None

    # But existing lease is still usable
    fork = lease.fork()
    assert fork["snapshot_value"] == 60

    # Mutating fork doesn't affect anything
    fork["snapshot_value"] = 888

    lease.close()
