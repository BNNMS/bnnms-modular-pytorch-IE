"""Deterministic tests for opaque, architecture-independent prefix storage."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, dataclass

import pytest

from bananamilkshakes.runtime.prefix_cache import (
    CompatibilityIdentity,
    InsertResult,
    MemoryBudget,
    MemoryUsage,
    OpaqueSnapshot,
    PrefixCache,
    SnapshotOwnershipError,
)


@dataclass(frozen=True)
class _OpaqueSnapshot(OpaqueSnapshot):
    values: tuple[int, ...]
    size: MemoryUsage


class _Codec:
    def __init__(self):
        self.capture_calls = 0
        self.fork_calls = 0
        self.release_calls = 0
        self.fail_reservation = False
        self.fail_capture = False
        self.fail_accounted = False
        self.fail_fork = 0
        self.fail_release = 0
        self.release_entered = None
        self.release_continue = None
        self._lock = threading.Lock()

    def reservation_bytes(self, state):
        if self.fail_reservation:
            self.fail_reservation = False
            raise RuntimeError("reservation callback failed")
        return MemoryUsage(state["cpu_bytes"], state["gpu_bytes"])

    def capture(self, state):
        with self._lock:
            self.capture_calls += 1
        if self.fail_capture:
            self.fail_capture = False
            raise RuntimeError("capture callback failed")
        return _OpaqueSnapshot(tuple(state["values"]), self.reservation_bytes(state))

    def accounted_bytes(self, snapshot):
        if self.fail_accounted:
            self.fail_accounted = False
            raise RuntimeError("accounted-bytes callback failed")
        return snapshot.size

    def fork(self, snapshot):
        with self._lock:
            self.fork_calls += 1
        if self.fail_fork:
            self.fail_fork -= 1
            raise RuntimeError("fork callback failed")
        return list(snapshot.values)

    def release(self, snapshot):
        with self._lock:
            self.release_calls += 1
        if self.release_entered is not None:
            self.release_entered.set()
        if self.release_continue is not None and not self.release_continue.wait(
            timeout=3
        ):
            raise RuntimeError("timed out waiting to finish release")
        if self.fail_release:
            self.fail_release -= 1
            raise RuntimeError("release callback failed")


def _identity(**overrides):
    values = {
        "residency_id": "res-A",
        "model_revision": "weights-r7",
        "adapter_identity": None,
        "adapter_revision": None,
        "execution_backend": "reference",
        "placement": "cpu",
        "state_format": "opaque-v1",
        "state_layout": "compact",
        "positional_config": "rope-default-v1",
        "security_namespace": "project-A",
    }
    values.update(overrides)
    return CompatibilityIdentity(**values)


def _state(values, cpu=1, gpu=0):
    return {"values": list(values), "cpu_bytes": cpu, "gpu_bytes": gpu}


def _insert(cache, identity, tokens, codec, values=None, cpu=1, gpu=0):
    if values is None:
        values = tokens
    return cache.insert(identity, tokens, _state(values, cpu, gpu), codec)


def test_identity_is_immutable_and_requires_explicit_compatibility_values():
    identity = _identity(adapter_identity="adapter-X", adapter_revision="rev-2")
    with pytest.raises(FrozenInstanceError):
        identity.model_revision = "mutated"
    with pytest.raises(ValueError, match="both be set"):
        _identity(adapter_identity="adapter-X")
    with pytest.raises(ValueError, match="model_revision"):
        _identity(model_revision="  ")


def test_exact_hits_misses_and_immutable_token_copy():
    cache = PrefixCache(MemoryBudget(cpu_bytes=16, gpu_bytes=0))
    codec = _Codec()
    identity = _identity()
    tokens = [1, 2, 3]
    assert _insert(cache, identity, tokens, codec) is InsertResult.INSERTED
    tokens[0] = 99

    hit = cache.lookup(identity, [1, 2, 3])
    assert hit is not None
    assert hit.prefix_length == 3
    assert hit.fork() == [1, 2, 3]
    hit.close()
    assert cache.lookup(identity, [1, 2, 4]) is None
    assert cache.lookup(identity, [1, 2]) is None
    stats = cache.statistics()
    assert (stats.hits, stats.misses, stats.exact_prefix_hits) == (1, 2, 1)
    assert stats.reused_tokens == 3


def test_longest_prefix_wins_and_divergence_never_approximates():
    cache = PrefixCache(MemoryBudget(32, 0))
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [5, 6], codec, values=[2]) is InsertResult.INSERTED
    assert (
        _insert(cache, identity, [5, 6, 7, 8], codec, values=[4])
        is InsertResult.INSERTED
    )

    lease = cache.lookup(identity, [5, 6, 7, 8, 9])
    assert lease is not None
    assert lease.prefix_length == 4
    assert lease.fork() == [4]
    lease.close()
    diverged = cache.lookup(identity, [5, 6, 70, 8])
    assert diverged is not None
    assert diverged.prefix_length == 2
    diverged.close()
    assert cache.lookup(identity, [50, 6, 7]) is None
    assert cache.statistics().partial_prefix_hits == 2


def test_forced_hash_collisions_are_resolved_by_exact_token_comparison():
    cache = PrefixCache(MemoryBudget(16, 0), hash_bits=1)
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [0, 1], codec, values=[10]) is InsertResult.INSERTED
    assert _insert(cache, identity, [2, 1], codec, values=[20]) is InsertResult.INSERTED

    lease = cache.lookup(identity, [2, 1, 9])
    assert lease is not None
    assert lease.prefix_length == 2
    assert lease.fork() == [20]
    lease.close()
    assert cache.lookup(identity, [4, 1]) is None


def test_all_identity_dimensions_and_security_namespace_isolate_entries():
    cache = PrefixCache(MemoryBudget(64, 0))
    codec = _Codec()
    identity = _identity(adapter_identity="adapter-A", adapter_revision="rev-1")
    tokens = [8, 9]
    assert _insert(cache, identity, tokens, codec) is InsertResult.INSERTED
    variants = [
        {"residency_id": "res-B"},
        {"model_revision": "weights-r8"},
        {"adapter_identity": "adapter-B"},
        {"adapter_revision": "rev-2"},
        {"execution_backend": "packed-avx2"},
        {"placement": "cpu-hybrid-decode"},
        {"state_format": "opaque-v2"},
        {"state_layout": "paged"},
        {"positional_config": "rope-scaled"},
        {"security_namespace": "project-B"},
    ]
    for changes in variants:
        assert (
            cache.lookup(_identity(**{**identity.__dict__, **changes}), tokens) is None
        )
    hit = cache.lookup(identity, tokens)
    assert hit is not None
    hit.close()
    assert cache.statistics().misses == len(variants)


def test_duplicate_insert_is_first_published_and_does_not_snapshot_again():
    cache = PrefixCache(MemoryBudget(8, 0))
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [1, 4], codec, values=[11]) is InsertResult.INSERTED
    calls = codec.capture_calls
    assert (
        _insert(cache, identity, [1, 4], codec, values=[22]) is InsertResult.DUPLICATE
    )
    assert codec.capture_calls == calls
    lease = cache.lookup(identity, [1, 4])
    assert lease is not None and lease.fork() == [11]
    lease.close()
    assert cache.statistics().duplicate_insertions == 1


def test_caller_and_consumer_mutation_cannot_modify_stored_snapshot():
    cache = PrefixCache(MemoryBudget(8, 0))
    codec = _Codec()
    identity = _identity()
    mutable_state = _state([3, 4, 5])
    assert cache.insert(identity, [3, 4], mutable_state, codec) is InsertResult.INSERTED
    mutable_state["values"][0] = 1000

    first = cache.lookup(identity, [3, 4])
    assert first is not None
    consumer_state = first.fork()
    consumer_state[0] = 2000
    second_state = first.fork()
    assert second_state == [3, 4, 5]
    assert not hasattr(first, "snapshot")
    first.close()


def test_codec_cannot_return_mutable_caller_state_as_the_snapshot():
    class AliasingCodec(_Codec):
        def capture(self, state):
            return state

    cache = PrefixCache(MemoryBudget(8, 0))
    codec = AliasingCodec()
    identity = _identity()
    state = _state([1, 2])
    with pytest.raises(SnapshotOwnershipError, match="detached"):
        cache.insert(identity, [1, 2], state, codec)
    state["values"][0] = 99
    assert state["values"] == [99, 2]
    stats = cache.statistics()
    assert stats.resident_bytes == stats.reserved_bytes == MemoryUsage()
    assert stats.resident_entries == 0


def test_cpu_gpu_accounting_and_statistics_are_immutable_and_private():
    cache = PrefixCache(MemoryBudget(cpu_bytes=8, gpu_bytes=8))
    codec = _Codec()
    identity = _identity()
    assert (
        _insert(cache, identity, [424242], codec, values=[7], cpu=3, gpu=5)
        is InsertResult.INSERTED
    )
    stats = cache.statistics()
    assert stats.resident_bytes == MemoryUsage(3, 5)
    assert stats.accounted_bytes == MemoryUsage(3, 5)
    assert stats.resident_entries == 1
    assert "424242" not in repr(stats)
    with pytest.raises(FrozenInstanceError):
        stats.hits = 100
    with pytest.raises(FrozenInstanceError):
        stats.resident_bytes.cpu_bytes = 0


def test_deterministic_lru_evicts_least_recently_used_entry():
    cache = PrefixCache(MemoryBudget(4, 0))
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [1], codec, cpu=2) is InsertResult.INSERTED
    assert _insert(cache, identity, [2], codec, cpu=2) is InsertResult.INSERTED
    lease = cache.lookup(identity, [1])
    assert lease is not None
    lease.close()
    assert _insert(cache, identity, [3], codec, cpu=2) is InsertResult.INSERTED
    assert cache.lookup(identity, [2]) is None
    newest = cache.lookup(identity, [3])
    oldest_recent = cache.lookup(identity, [1])
    assert newest is not None and oldest_recent is not None
    newest.close()
    oldest_recent.close()
    assert cache.statistics().evictions == 1


def test_oversized_entries_are_rejected_without_capture_or_eviction():
    cache = PrefixCache(MemoryBudget(cpu_bytes=4, gpu_bytes=2))
    codec = _Codec()
    identity = _identity()
    assert (
        _insert(cache, identity, [1], codec, cpu=5) is InsertResult.REJECTED_OVERSIZED
    )
    assert (
        _insert(cache, identity, [2], codec, gpu=3) is InsertResult.REJECTED_OVERSIZED
    )
    assert codec.capture_calls == 0
    stats = cache.statistics()
    assert stats.resident_entries == 0
    assert stats.accounted_bytes == MemoryUsage()
    assert stats.rejected_insertions == 2


def test_active_lease_prevents_eviction_and_retains_accounting_until_release():
    cache = PrefixCache(MemoryBudget(2, 0))
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [1], codec, cpu=2) is InsertResult.INSERTED
    lease = cache.lookup(identity, [1])
    assert lease is not None
    assert _insert(cache, identity, [2], codec, cpu=2) is InsertResult.REJECTED_CAPACITY
    assert cache.statistics().resident_bytes.cpu_bytes == 2
    assert lease.fork() == [1]
    lease.close()
    assert _insert(cache, identity, [2], codec, cpu=2) is InsertResult.INSERTED
    stats = cache.statistics()
    assert stats.resident_bytes.cpu_bytes == 2
    assert stats.resident_entries == 1
    assert stats.evictions == 1


def test_invalidation_removes_lookup_immediately_but_leased_snapshot_survives():
    cache = PrefixCache(MemoryBudget(4, 0))
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [4, 5], codec, cpu=4) is InsertResult.INSERTED
    lease = cache.lookup(identity, [4, 5, 6])
    assert lease is not None
    assert cache.invalidate_identity(identity) == 1
    assert cache.lookup(identity, [4, 5]) is None
    assert cache.statistics().resident_bytes.cpu_bytes == 4
    assert cache.statistics().active_leases == 1
    assert lease.fork() == [4, 5]
    lease.close()
    lease.close()
    assert cache.statistics().resident_bytes == MemoryUsage()
    assert cache.statistics().active_leases == 0
    assert cache.invalidate_residency(identity.residency_id) == 0


def test_residency_invalidation_isolates_all_identities_for_that_residency():
    cache = PrefixCache(MemoryBudget(16, 0))
    codec = _Codec()
    one = _identity(model_revision="r1")
    two = _identity(model_revision="r2")
    other_residency = _identity(residency_id="res-other")
    for ident in (one, two, other_residency):
        assert _insert(cache, ident, [1, 2], codec) is InsertResult.INSERTED
    assert cache.invalidate_residency("res-A") == 2
    assert cache.lookup(one, [1, 2]) is None
    assert cache.lookup(two, [1, 2]) is None
    hit = cache.lookup(other_residency, [1, 2])
    assert hit is not None
    hit.close()


def test_release_failure_keeps_bytes_charged_until_collect_succeeds():
    cache = PrefixCache(MemoryBudget(4, 0))
    codec = _Codec()
    identity = _identity()
    assert _insert(cache, identity, [1], codec, cpu=4) is InsertResult.INSERTED
    codec.fail_release = 1
    assert cache.invalidate_identity(identity) == 1
    assert cache.statistics().resident_bytes == MemoryUsage(4, 0)
    assert cache.statistics().resident_entries == 1
    result = cache.collect()
    assert result.released == 1
    assert result.failures == 0
    assert cache.statistics().resident_bytes == MemoryUsage()
    assert cache.statistics().release_failures == 1


def test_callback_failures_are_atomic_and_forks_remain_retryable():
    cache = PrefixCache(MemoryBudget(8, 0))
    codec = _Codec()
    identity = _identity()
    codec.fail_reservation = True
    with pytest.raises(RuntimeError, match="reservation callback"):
        _insert(cache, identity, [1], codec)
    codec.fail_capture = True
    with pytest.raises(RuntimeError, match="capture callback"):
        _insert(cache, identity, [1], codec)
    codec.fail_accounted = True
    with pytest.raises(RuntimeError, match="accounted-bytes callback"):
        _insert(cache, identity, [1], codec)
    stats = cache.statistics()
    assert stats.resident_bytes == stats.reserved_bytes == MemoryUsage()
    assert stats.resident_entries == 0

    assert _insert(cache, identity, [1], codec) is InsertResult.INSERTED
    lease = cache.lookup(identity, [1])
    assert lease is not None
    codec.fail_fork = 1
    with pytest.raises(RuntimeError, match="fork callback"):
        lease.fork()
    assert cache.statistics().active_leases == 1
    assert lease.fork() == [1]
    lease.close()
    assert cache.statistics().snapshot_callback_failures == 4


def test_failed_release_of_unpublished_snapshot_is_retained_and_collectable():
    cache = PrefixCache(MemoryBudget(8, 0))
    codec = _Codec()
    identity = _identity()
    codec.fail_accounted = True
    codec.fail_release = 1
    with pytest.raises(RuntimeError, match="accounted-bytes callback"):
        _insert(cache, identity, [7], codec, cpu=3)
    stats = cache.statistics()
    assert stats.resident_bytes == MemoryUsage(3, 0)
    assert stats.resident_entries == 1
    assert stats.reserved_bytes == MemoryUsage()
    assert cache.lookup(identity, [7]) is None
    assert cache.collect().released == 1
    assert cache.statistics().resident_bytes == MemoryUsage()


def test_concurrent_duplicate_insert_has_one_winner_and_lookup_is_safe():
    cache = PrefixCache(MemoryBudget(64, 0))
    codec = _Codec()
    identity = _identity()
    barrier = threading.Barrier(8)

    def insert_same():
        barrier.wait(timeout=2)
        return _insert(cache, identity, [1, 2, 3], codec)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: insert_same(), range(8)))
    assert results.count(InsertResult.INSERTED) == 1
    assert results.count(InsertResult.DUPLICATE) == 7

    def read_many():
        for _ in range(30):
            lease = cache.lookup(identity, [1, 2, 3, 4])
            assert lease is not None
            assert lease.fork() == [1, 2, 3]
            lease.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(read_many) for _ in range(8)]
        for future in futures:
            future.result(timeout=3)
    stats = cache.statistics()
    assert stats.active_leases == 0
    assert stats.hits == 240
    assert stats.insertions == 1


def test_snapshot_callbacks_run_without_cache_lock_during_eviction():
    cache = PrefixCache(MemoryBudget(4, 0))
    codec = _Codec()
    identity = _identity()
    for token in (1, 2):
        assert _insert(cache, identity, [token], codec, cpu=2) is InsertResult.INSERTED
    pinned = cache.lookup(identity, [1])
    assert pinned is not None
    codec.release_entered = threading.Event()
    codec.release_continue = threading.Event()

    with ThreadPoolExecutor(max_workers=2) as pool:
        insertion = pool.submit(_insert, cache, identity, [3], codec, None, 2, 0)
        assert codec.release_entered.wait(timeout=2)
        lookup = pool.submit(cache.lookup, identity, [1])
        concurrently_acquired = lookup.result(timeout=1)
        assert concurrently_acquired is not None
        concurrently_acquired.close()
        codec.release_continue.set()
        assert insertion.result(timeout=2) is InsertResult.INSERTED
    pinned.close()
    codec.release_entered = None
    codec.release_continue = None
    assert cache.lookup(identity, [2]) is None
    final_hit = cache.lookup(identity, [3])
    assert final_hit is not None
    final_hit.close()


def test_pending_insert_is_cancelled_by_invalidation_without_partial_publish():
    cache = PrefixCache(MemoryBudget(8, 0))
    codec = _Codec()
    identity = _identity()
    entered = threading.Event()
    continue_capture = threading.Event()
    original_capture = codec.capture

    def slow_capture(state):
        entered.set()
        if not continue_capture.wait(timeout=2):
            raise RuntimeError("timed out waiting to finish capture")
        return original_capture(state)

    codec.capture = slow_capture
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_insert, cache, identity, [1, 2], codec)
        assert entered.wait(timeout=2)
        assert cache.invalidate_identity(identity) == 0
        continue_capture.set()
        assert future.result(timeout=2) is InsertResult.REJECTED_INVALIDATED
    assert cache.lookup(identity, [1, 2]) is None
    assert cache.statistics().resident_bytes == MemoryUsage()
    assert cache.statistics().reserved_bytes == MemoryUsage()


def test_invalid_inputs_and_closed_cache_contract():
    with pytest.raises(ValueError, match="nonnegative"):
        MemoryBudget(-1, 0)
    with pytest.raises(ValueError, match="hash_bits"):
        PrefixCache(MemoryBudget(1, 1), hash_bits=0)
    cache = PrefixCache(MemoryBudget(4, 0))
    codec = _Codec()
    identity = _identity()
    for bad_tokens in ([], (), "12", b"12", [True], [-1], [1.0]):
        with pytest.raises((TypeError, ValueError)):
            cache.lookup(identity, bad_tokens)
    with pytest.raises(TypeError, match="CompatibilityIdentity"):
        cache.lookup("identity", [1])
    assert _insert(cache, identity, [1], codec) is InsertResult.INSERTED
    lease = cache.lookup(identity, [1])
    assert lease is not None
    cache.close()
    assert lease.fork() == [1]
    with pytest.raises(RuntimeError, match="closed"):
        cache.lookup(identity, [1])
    with pytest.raises(RuntimeError, match="closed"):
        _insert(cache, identity, [2], codec)
    lease.close()
    lease.close()
    assert cache.statistics().resident_bytes == MemoryUsage()


def test_cache_accounting_stays_nonnegative_under_concurrent_eviction_and_release():
    cache = PrefixCache(MemoryBudget(cpu_bytes=12, gpu_bytes=0))
    codec = _Codec()
    identity = _identity()
    for token in range(6):
        assert _insert(cache, identity, [token], codec, cpu=2) is InsertResult.INSERTED

    barrier = threading.Barrier(6)

    def worker(worker_id):
        barrier.wait(timeout=2)
        for round_id in range(20):
            token = (worker_id + round_id) % 6
            lease = cache.lookup(identity, [token])
            if lease is not None:
                lease.fork()
                lease.close()
            _insert(cache, identity, [10 + worker_id * 20 + round_id], codec, cpu=2)
            stats = cache.statistics()
            assert stats.resident_bytes.cpu_bytes >= 0
            assert stats.reserved_bytes.cpu_bytes >= 0
            assert stats.active_leases >= 0
            assert stats.accounted_bytes.cpu_bytes <= 12

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(worker, index) for index in range(6)]
        for future in futures:
            future.result(timeout=5)
    assert cache.statistics().active_leases == 0
    assert cache.statistics().accounted_bytes.cpu_bytes <= 12
