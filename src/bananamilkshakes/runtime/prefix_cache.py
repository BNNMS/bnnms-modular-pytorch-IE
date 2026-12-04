"""Architecture-independent, bounded cache for exact token prefixes.

The cache stores only opaque immutable snapshots created by a caller-provided
codec. It has no dependency on Transformer KV tensors or any particular model.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, Self


@dataclass(frozen=True)
class CompatibilityIdentity:
    """Complete immutable compatibility and security namespace for a snapshot.

    Revision strings are supplied explicitly by the caller. ``None`` adapter
    identity/revision means the explicit no-adapter state. All other fields are
    required canonical strings, including positional configuration and layout.
    """

    residency_id: str
    model_revision: str
    adapter_identity: str | None
    adapter_revision: str | None
    execution_backend: str
    placement: str
    state_format: str
    state_layout: str
    positional_config: str
    security_namespace: str

    def __post_init__(self) -> None:
        required = (
            "residency_id",
            "model_revision",
            "execution_backend",
            "placement",
            "state_format",
            "state_layout",
            "positional_config",
            "security_namespace",
        )
        for name in required:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if (self.adapter_identity is None) != (self.adapter_revision is None):
            raise ValueError(
                "adapter_identity and adapter_revision must both be set or both be None"
            )
        for name in ("adapter_identity", "adapter_revision"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be None or a nonempty string")


@dataclass(frozen=True)
class MemoryUsage:
    """Accounted snapshot payload bytes by placement category."""

    cpu_bytes: int = 0
    gpu_bytes: int = 0

    def __post_init__(self) -> None:
        for name in ("cpu_bytes", "gpu_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    def __add__(self, other: MemoryUsage) -> MemoryUsage:
        if not isinstance(other, MemoryUsage):
            return NotImplemented
        return MemoryUsage(
            self.cpu_bytes + other.cpu_bytes,
            self.gpu_bytes + other.gpu_bytes,
        )

    def __sub__(self, other: MemoryUsage) -> MemoryUsage:
        if not isinstance(other, MemoryUsage):
            return NotImplemented
        result = MemoryUsage(
            self.cpu_bytes - other.cpu_bytes,
            self.gpu_bytes - other.gpu_bytes,
        )
        return result

    def fits_within(self, limit: MemoryUsage) -> bool:
        return self.cpu_bytes <= limit.cpu_bytes and self.gpu_bytes <= limit.gpu_bytes

    @property
    def total_bytes(self) -> int:
        return self.cpu_bytes + self.gpu_bytes


@dataclass(frozen=True)
class MemoryBudget:
    """Caller-configured hard byte ceilings. No hardware probing is performed."""

    cpu_bytes: int
    gpu_bytes: int

    def __post_init__(self) -> None:
        MemoryUsage(self.cpu_bytes, self.gpu_bytes)

    def as_usage(self) -> MemoryUsage:
        return MemoryUsage(self.cpu_bytes, self.gpu_bytes)


class OpaqueSnapshot:
    """Marker base for cache-owned, immutable architecture snapshots.

    Implementations should be frozen objects with no public mutable payload.
    Only the associated ``SnapshotCodec`` interprets the snapshot.
    """

    __slots__ = ()


class SnapshotOwnershipError(ValueError):
    """A codec returned state that does not satisfy detached snapshot ownership."""


class SnapshotCodec(Protocol):
    """Architecture-owned operations for freezing and forking opaque state.

    ``reservation_bytes`` runs before capture and must return an upper bound on
    the bytes the captured snapshot will account. ``capture`` must detach from
    mutable caller-owned state and return an immutable cache-owned object.
    ``accounted_bytes`` reports exact logical payload bytes for that object.
    ``fork`` must return state independently mutable by one consumer. ``release``
    must be idempotent because a failed release may be retried by ``collect``.

    Every callback is invoked without the cache lock held. A callback that raises
    before returning a snapshot transfers no ownership. After ``capture`` returns,
    the cache owns the snapshot and will release it after eviction/invalidation and
    the final active lease release.
    """

    def reservation_bytes(self, state: Any) -> MemoryUsage: ...

    def capture(self, state: Any) -> OpaqueSnapshot: ...

    def accounted_bytes(self, snapshot: OpaqueSnapshot) -> MemoryUsage: ...

    def fork(self, snapshot: OpaqueSnapshot) -> Any: ...

    def release(self, snapshot: OpaqueSnapshot) -> None: ...


class InsertResult(StrEnum):
    INSERTED = "inserted"
    DUPLICATE = "duplicate"
    REJECTED_OVERSIZED = "rejected_oversized"
    REJECTED_CAPACITY = "rejected_capacity"
    REJECTED_INVALIDATED = "rejected_invalidated"


@dataclass(frozen=True)
class CollectionResult:
    released: int
    failures: int


@dataclass(frozen=True)
class PrefixCacheStats:
    """Immutable counters and current accounting, with no prompt material."""

    hits: int
    misses: int
    exact_prefix_hits: int
    partial_prefix_hits: int
    reused_tokens: int
    insertions: int
    duplicate_insertions: int
    evictions: int
    rejected_insertions: int
    invalidated_entries: int
    active_leases: int
    resident_entries: int
    resident_bytes: MemoryUsage
    reserved_bytes: MemoryUsage
    release_failures: int
    snapshot_callback_failures: int

    @property
    def accounted_bytes(self) -> MemoryUsage:
        return self.resident_bytes + self.reserved_bytes


@dataclass
class _Entry:
    entry_id: int
    identity: CompatibilityIdentity
    tokens: tuple[int, ...]
    digest: int
    codec: SnapshotCodec
    snapshot: OpaqueSnapshot
    size: MemoryUsage
    lease_count: int = 0
    indexed: bool = True
    retired: bool = False
    release_in_progress: bool = False


@dataclass
class _Orphan:
    """Captured snapshot whose size callback or release callback failed."""

    orphan_id: int
    codec: SnapshotCodec
    snapshot: OpaqueSnapshot
    charge: MemoryUsage
    release_in_progress: bool = False


@dataclass
class _Pending:
    identity: CompatibilityIdentity
    tokens: tuple[int, ...]
    identity_epoch: int
    residency_epoch: int
    reservation: MemoryUsage = MemoryUsage()
    reserved: bool = False
    cancelled: bool = False


class PrefixLease:
    """Active pin on an opaque prefix snapshot.

    The stored snapshot is never exposed. ``fork`` delegates architecture-specific
    cloning to the codec and returns consumer-owned state. Call ``close`` or use
    the lease as a context manager to release the pin. Closing is idempotent.
    """

    def __init__(self, cache: PrefixCache, entry: _Entry):
        self._cache = cache
        self._entry = entry
        self._lock = threading.Lock()
        self._closed = False
        self._active_forks = 0
        self._pin_released = False

    @property
    def identity(self) -> CompatibilityIdentity:
        return self._entry.identity

    @property
    def prefix_length(self) -> int:
        return len(self._entry.tokens)

    def fork(self) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Prefix lease is closed")
            self._active_forks += 1
        try:
            return self._entry.codec.fork(self._entry.snapshot)
        except BaseException:
            self._cache._record_callback_failure()
            raise
        finally:
            release_pin = False
            with self._lock:
                self._active_forks -= 1
                if self._closed and self._active_forks == 0 and not self._pin_released:
                    self._pin_released = True
                    release_pin = True
            if release_pin:
                self._cache._release_lease(self._entry)

    def close(self) -> None:
        release_pin = False
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active_forks == 0 and not self._pin_released:
                self._pin_released = True
                release_pin = True
        if release_pin:
            self._cache._release_lease(self._entry)

    def __enter__(self) -> Self:
        with self._lock:
            if self._closed:
                raise RuntimeError("Prefix lease is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class PrefixCache:
    """Thread-safe exact-prefix snapshot index with byte-bounded LRU storage.

    Lookup hashes a query once in O(n), then visits possible prefix lengths from
    longest to shortest. It verifies exact tokens in each matching digest bucket,
    so hash collisions can never create a false hit. Normal expected lookup cost is
    O(n); adversarial collision buckets add exact-comparison work. Insertion hashes
    its token sequence in O(n), then performs expected O(1) index publication plus
    any required LRU eviction work.

    All public synchronization points are under one short-held lock. Snapshot
    callbacks, forks, releases, and reservation sizing run outside that lock.
    """

    _HASH_BASE = 0x100000001B3
    _HASH_SEED = 0x9E3779B97F4A7C15
    _HASH_WIDTH = 128

    def __init__(self, budget: MemoryBudget, *, hash_bits: int = 128):
        if not isinstance(budget, MemoryBudget):
            raise TypeError("budget must be a MemoryBudget")
        if type(hash_bits) is not int or not 1 <= hash_bits <= self._HASH_WIDTH:
            raise ValueError(f"hash_bits must be in [1, {self._HASH_WIDTH}]")
        self._budget = budget.as_usage()
        self._hash_mask = (1 << hash_bits) - 1
        self._lock = threading.Lock()
        self._index: dict[tuple[CompatibilityIdentity, int, int], list[_Entry]] = {}
        self._lru: OrderedDict[int, _Entry] = OrderedDict()
        self._entries: dict[int, _Entry] = {}
        self._orphans: dict[int, _Orphan] = {}
        self._pending: dict[
            tuple[CompatibilityIdentity, tuple[int, ...]], _Pending
        ] = {}
        self._identity_epochs: dict[CompatibilityIdentity, int] = {}
        self._residency_epochs: dict[str, int] = {}
        self._resident_bytes = MemoryUsage()
        self._reserved_bytes = MemoryUsage()
        self._next_id = 1
        self._closed = False
        self._counters = {
            "hits": 0,
            "misses": 0,
            "exact_prefix_hits": 0,
            "partial_prefix_hits": 0,
            "reused_tokens": 0,
            "insertions": 0,
            "duplicate_insertions": 0,
            "evictions": 0,
            "rejected_insertions": 0,
            "invalidated_entries": 0,
            "active_leases": 0,
            "release_failures": 0,
            "snapshot_callback_failures": 0,
        }

    @property
    def budget(self) -> MemoryBudget:
        return MemoryBudget(self._budget.cpu_bytes, self._budget.gpu_bytes)

    def lookup(
        self,
        identity: CompatibilityIdentity,
        token_ids: Sequence[int],
    ) -> PrefixLease | None:
        identity = self._validate_identity(identity)
        tokens = self._copy_tokens(token_ids)
        digests = self._prefix_digests(tokens)
        with self._lock:
            self._require_open_locked()
            for length in range(len(tokens), 0, -1):
                bucket = self._index.get((identity, length, digests[length - 1]), ())
                if not bucket:
                    continue
                query_prefix = tokens[:length]
                for entry in bucket:
                    if entry.indexed and entry.tokens == query_prefix:
                        entry.lease_count += 1
                        self._counters["active_leases"] += 1
                        self._lru.move_to_end(entry.entry_id)
                        self._counters["hits"] += 1
                        self._counters[
                            "exact_prefix_hits"
                            if length == len(tokens)
                            else "partial_prefix_hits"
                        ] += 1
                        self._counters["reused_tokens"] += length
                        return PrefixLease(self, entry)
            self._counters["misses"] += 1
            return None

    def insert(
        self,
        identity: CompatibilityIdentity,
        token_ids: Sequence[int],
        state: Any,
        codec: SnapshotCodec,
    ) -> InsertResult:
        identity = self._validate_identity(identity)
        tokens = self._copy_tokens(token_ids)
        if codec is None:
            raise TypeError("codec must implement SnapshotCodec")
        digest = self._prefix_digests(tokens)[-1]
        pending_key = (identity, tokens)
        pending = self._begin_insert(identity, tokens, digest, pending_key)
        if pending is None:
            with self._lock:
                self._counters["duplicate_insertions"] += 1
            return InsertResult.DUPLICATE

        try:
            reservation = codec.reservation_bytes(state)
            if not isinstance(reservation, MemoryUsage):
                raise TypeError("reservation_bytes must return MemoryUsage")
        except BaseException:
            self._reject_pending(pending, callback_failure=True)
            raise
        pending.reservation = reservation

        if not reservation.fits_within(self._budget):
            self._reject_pending(pending)
            return InsertResult.REJECTED_OVERSIZED

        result = self._reserve_capacity(pending)
        if result is not None:
            return result

        try:
            snapshot = codec.capture(state)
        except BaseException:
            self._reject_pending(pending, callback_failure=True)
            raise
        if snapshot is state:
            self._reject_pending(pending)
            raise SnapshotOwnershipError(
                "capture must return a detached cache-owned snapshot"
            )
        if not isinstance(snapshot, OpaqueSnapshot):
            self._reject_pending(pending, callback_failure=True)
            raise SnapshotOwnershipError(
                "capture must return an OpaqueSnapshot implementation"
            )

        try:
            size = codec.accounted_bytes(snapshot)
            if not isinstance(size, MemoryUsage):
                raise TypeError("accounted_bytes must return MemoryUsage")
        except BaseException:
            self._discard_snapshot(pending, codec, snapshot, reservation)
            with self._lock:
                self._counters["snapshot_callback_failures"] += 1
            raise

        if not size.fits_within(reservation):
            self._discard_snapshot(pending, codec, snapshot, size)
            raise ValueError("Snapshot accounted bytes exceed the reserved upper bound")

        with self._lock:
            if not self._pending_is_current_locked(pending):
                publish = False
                duplicate = False
            else:
                duplicate = (
                    self._find_exact_locked(identity, tokens, digest) is not None
                )
                if duplicate:
                    publish = False
                    self._finish_pending_locked(pending)
                    self._counters["duplicate_insertions"] += 1
                else:
                    entry_id = self._allocate_id_locked()
                    entry = _Entry(
                        entry_id=entry_id,
                        identity=identity,
                        tokens=tokens,
                        digest=digest,
                        codec=codec,
                        snapshot=snapshot,
                        size=size,
                    )
                    self._reserved_bytes = self._reserved_bytes - reservation
                    pending.reserved = False
                    self._resident_bytes = self._resident_bytes + size
                    self._entries[entry_id] = entry
                    self._index.setdefault((identity, len(tokens), digest), []).append(
                        entry
                    )
                    self._lru[entry_id] = entry
                    self._finish_pending_locked(pending)
                    self._counters["insertions"] += 1
                    publish = True
        if publish:
            return InsertResult.INSERTED

        self._discard_snapshot(pending, codec, snapshot, size, count_rejected=False)
        if duplicate:
            return InsertResult.DUPLICATE
        return InsertResult.REJECTED_INVALIDATED

    def invalidate_identity(self, identity: CompatibilityIdentity) -> int:
        identity = self._validate_identity(identity)
        to_release: list[_Entry] = []
        with self._lock:
            if self._closed:
                return 0
            self._identity_epochs[identity] = self._identity_epochs.get(identity, 0) + 1
            for pending in self._pending.values():
                if pending.identity == identity:
                    pending.cancelled = True
            retired = [
                entry for entry in self._lru.values() if entry.identity == identity
            ]
            for entry in retired:
                self._retire_locked(entry, eviction=False)
                self._counters["invalidated_entries"] += 1
                if self._begin_release_locked(entry):
                    to_release.append(entry)
        self._release_entries(to_release)
        return len(retired)

    def invalidate_residency(self, residency_id: str) -> int:
        if not isinstance(residency_id, str) or not residency_id.strip():
            raise ValueError("residency_id must be a nonempty string")
        to_release: list[_Entry] = []
        with self._lock:
            if self._closed:
                return 0
            self._residency_epochs[residency_id] = (
                self._residency_epochs.get(residency_id, 0) + 1
            )
            for pending in self._pending.values():
                if pending.identity.residency_id == residency_id:
                    pending.cancelled = True
            retired = [
                entry
                for entry in self._lru.values()
                if entry.identity.residency_id == residency_id
            ]
            for entry in retired:
                self._retire_locked(entry, eviction=False)
                self._counters["invalidated_entries"] += 1
                if self._begin_release_locked(entry):
                    to_release.append(entry)
        self._release_entries(to_release)
        return len(retired)

    def collect(self) -> CollectionResult:
        """Retry release callbacks for retired snapshots whose release failed."""
        entries: list[_Entry] = []
        orphans: list[_Orphan] = []
        with self._lock:
            for entry in self._entries.values():
                if (
                    entry.retired
                    and entry.lease_count == 0
                    and self._begin_release_locked(entry)
                ):
                    entries.append(entry)
            for orphan in self._orphans.values():
                if not orphan.release_in_progress:
                    orphan.release_in_progress = True
                    orphans.append(orphan)
        released, failed = self._release_entries(entries)
        orphan_released, orphan_failed = self._release_orphans(orphans)
        return CollectionResult(released + orphan_released, failed + orphan_failed)

    def statistics(self) -> PrefixCacheStats:
        with self._lock:
            return PrefixCacheStats(
                **self._counters,
                resident_entries=len(self._entries) + len(self._orphans),
                resident_bytes=self._resident_bytes,
                reserved_bytes=self._reserved_bytes,
            )

    def close(self) -> CollectionResult:
        """Retire all entries. Existing leases remain valid until they close."""
        to_release: list[_Entry] = []
        with self._lock:
            if self._closed:
                return CollectionResult(0, 0)
            self._closed = True
            for pending in self._pending.values():
                pending.cancelled = True
            entries = list(self._lru.values())
            for entry in entries:
                self._retire_locked(entry, eviction=False)
                self._counters["invalidated_entries"] += 1
                if self._begin_release_locked(entry):
                    to_release.append(entry)
        released, failed = self._release_entries(to_release)
        return CollectionResult(released, failed)

    def _begin_insert(
        self,
        identity: CompatibilityIdentity,
        tokens: tuple[int, ...],
        digest: int,
        pending_key: tuple[CompatibilityIdentity, tuple[int, ...]],
    ) -> _Pending | None:
        with self._lock:
            self._require_open_locked()
            if self._find_exact_locked(identity, tokens, digest) is not None:
                return None
            if pending_key in self._pending:
                return None
            pending = _Pending(
                identity=identity,
                tokens=tokens,
                identity_epoch=self._identity_epochs.get(identity, 0),
                residency_epoch=self._residency_epochs.get(identity.residency_id, 0),
            )
            self._pending[pending_key] = pending
            return pending

    def _reserve_capacity(self, pending: _Pending) -> InsertResult | None:
        while True:
            to_release: list[_Entry] = []
            with self._lock:
                if not self._pending_is_current_locked(pending):
                    self._finish_pending_locked(pending)
                    self._counters["rejected_insertions"] += 1
                    return InsertResult.REJECTED_INVALIDATED
                if self._fits_locked(pending.reservation):
                    self._reserved_bytes = self._reserved_bytes + pending.reservation
                    pending.reserved = True
                    return None
                candidates = self._eviction_plan_locked(pending.reservation)
                if candidates is None:
                    self._finish_pending_locked(pending)
                    self._counters["rejected_insertions"] += 1
                    return InsertResult.REJECTED_CAPACITY
                for entry in candidates:
                    self._retire_locked(entry, eviction=True)
                    if self._begin_release_locked(entry):
                        to_release.append(entry)
            self._release_entries(to_release)

    def _eviction_plan_locked(self, request: MemoryUsage) -> list[_Entry] | None:
        current = self._resident_bytes + self._reserved_bytes
        need_cpu = max(
            0, current.cpu_bytes + request.cpu_bytes - self._budget.cpu_bytes
        )
        need_gpu = max(
            0, current.gpu_bytes + request.gpu_bytes - self._budget.gpu_bytes
        )
        if need_cpu == 0 and need_gpu == 0:
            return []
        freed_cpu = freed_gpu = 0
        chosen = []
        for entry in self._lru.values():
            if entry.lease_count:
                continue
            chosen.append(entry)
            freed_cpu += entry.size.cpu_bytes
            freed_gpu += entry.size.gpu_bytes
            if freed_cpu >= need_cpu and freed_gpu >= need_gpu:
                return chosen
        return None

    def _fits_locked(self, request: MemoryUsage) -> bool:
        return (self._resident_bytes + self._reserved_bytes + request).fits_within(
            self._budget
        )

    def _pending_is_current_locked(self, pending: _Pending) -> bool:
        return (
            not self._closed
            and not pending.cancelled
            and self._pending.get((pending.identity, pending.tokens)) is pending
            and self._identity_epochs.get(pending.identity, 0) == pending.identity_epoch
            and self._residency_epochs.get(pending.identity.residency_id, 0)
            == pending.residency_epoch
        )

    def _finish_pending_locked(self, pending: _Pending) -> None:
        key = (pending.identity, pending.tokens)
        if self._pending.get(key) is pending:
            del self._pending[key]
        if pending.reserved:
            self._reserved_bytes = self._reserved_bytes - pending.reservation
            pending.reserved = False

    def _reject_pending(
        self, pending: _Pending, *, callback_failure: bool = False
    ) -> None:
        with self._lock:
            self._finish_pending_locked(pending)
            self._counters["rejected_insertions"] += 1
            if callback_failure:
                self._counters["snapshot_callback_failures"] += 1

    def _discard_snapshot(
        self,
        pending: _Pending,
        codec: SnapshotCodec,
        snapshot: OpaqueSnapshot,
        charge: MemoryUsage,
        *,
        count_rejected: bool = True,
    ) -> bool:
        try:
            codec.release(snapshot)
        except BaseException as error:
            with self._lock:
                self._counters["release_failures"] += 1
                self._retain_orphan_locked(pending, codec, snapshot, charge)
                if count_rejected:
                    self._counters["rejected_insertions"] += 1
            if isinstance(error, Exception):
                return False
            raise
        with self._lock:
            self._finish_pending_locked(pending)
            if count_rejected:
                self._counters["rejected_insertions"] += 1
        return True

    def _retain_orphan_locked(
        self,
        pending: _Pending,
        codec: SnapshotCodec,
        snapshot: OpaqueSnapshot,
        charge: MemoryUsage,
    ) -> None:
        if pending.reserved:
            self._reserved_bytes = self._reserved_bytes - pending.reservation
            pending.reserved = False
        self._resident_bytes = self._resident_bytes + charge
        orphan_id = self._allocate_id_locked()
        self._orphans[orphan_id] = _Orphan(orphan_id, codec, snapshot, charge)
        self._finish_pending_locked(pending)

    def _release_lease(self, entry: _Entry) -> None:
        to_release = False
        with self._lock:
            if entry.lease_count <= 0:
                raise RuntimeError("Prefix lease accounting underflow")
            entry.lease_count -= 1
            self._counters["active_leases"] -= 1
            if entry.retired and entry.lease_count == 0:
                to_release = self._begin_release_locked(entry)
        if to_release:
            self._release_entry(entry)

    def _release_entries(self, entries: list[_Entry]) -> tuple[int, int]:
        released = failures = 0
        for entry in entries:
            if self._release_entry(entry):
                released += 1
            else:
                failures += 1
        return released, failures

    def _release_entry(self, entry: _Entry) -> bool:
        snapshot = entry.snapshot
        try:
            entry.codec.release(snapshot)
        except BaseException as error:
            with self._lock:
                entry.release_in_progress = False
                self._counters["release_failures"] += 1
            if isinstance(error, Exception):
                return False
            raise
        with self._lock:
            if self._entries.pop(entry.entry_id, None) is not None:
                self._resident_bytes = self._resident_bytes - entry.size
                entry.snapshot = None
            entry.release_in_progress = False
        return True

    def _release_orphans(self, orphans: list[_Orphan]) -> tuple[int, int]:
        released = failures = 0
        for orphan in orphans:
            try:
                orphan.codec.release(orphan.snapshot)
            except BaseException as error:
                with self._lock:
                    orphan.release_in_progress = False
                    self._counters["release_failures"] += 1
                if isinstance(error, Exception):
                    failures += 1
                    continue
                raise
            else:
                with self._lock:
                    if self._orphans.pop(orphan.orphan_id, None) is not None:
                        self._resident_bytes = self._resident_bytes - orphan.charge
                        released += 1
        return released, failures

    def _begin_release_locked(self, entry: _Entry) -> bool:
        if entry.lease_count or entry.release_in_progress or not entry.retired:
            return False
        entry.release_in_progress = True
        return True

    def _retire_locked(self, entry: _Entry, *, eviction: bool) -> None:
        if not entry.indexed:
            return
        bucket_key = (entry.identity, len(entry.tokens), entry.digest)
        bucket = self._index[bucket_key]
        bucket.remove(entry)
        if not bucket:
            del self._index[bucket_key]
        self._lru.pop(entry.entry_id, None)
        entry.indexed = False
        entry.retired = True
        if eviction:
            self._counters["evictions"] += 1

    def _find_exact_locked(
        self,
        identity: CompatibilityIdentity,
        tokens: tuple[int, ...],
        digest: int,
    ) -> _Entry | None:
        for entry in self._index.get((identity, len(tokens), digest), ()):
            if entry.indexed and entry.tokens == tokens:
                return entry
        return None

    def _allocate_id_locked(self) -> int:
        identifier = self._next_id
        self._next_id += 1
        return identifier

    def _require_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("Prefix cache is closed")

    def _record_callback_failure(self) -> None:
        with self._lock:
            self._counters["snapshot_callback_failures"] += 1

    @staticmethod
    def _validate_identity(identity: CompatibilityIdentity) -> CompatibilityIdentity:
        if not isinstance(identity, CompatibilityIdentity):
            raise TypeError("identity must be a CompatibilityIdentity")
        return identity

    @staticmethod
    def _copy_tokens(token_ids: Sequence[int]) -> tuple[int, ...]:
        if isinstance(token_ids, (str, bytes, bytearray)) or not isinstance(
            token_ids, Sequence
        ):
            raise TypeError("token_ids must be a finite integer sequence")
        tokens = tuple(token_ids)
        if not tokens:
            raise ValueError("token_ids must be nonempty")
        for token in tokens:
            if type(token) is not int or token < 0:
                raise ValueError("token_ids must contain nonnegative integers")
        return tokens

    def _prefix_digests(self, tokens: tuple[int, ...]) -> list[int]:
        digest = self._HASH_SEED & self._hash_mask
        digests = []
        for token in tokens:
            digest = ((digest * self._HASH_BASE) ^ (token + 1)) & self._hash_mask
            digests.append(digest)
        return digests


__all__ = [
    "CollectionResult",
    "CompatibilityIdentity",
    "InsertResult",
    "MemoryBudget",
    "MemoryUsage",
    "OpaqueSnapshot",
    "PrefixCache",
    "PrefixCacheStats",
    "PrefixLease",
    "SnapshotCodec",
    "SnapshotOwnershipError",
]
