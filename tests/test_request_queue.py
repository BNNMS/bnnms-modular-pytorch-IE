"""Deterministic tests for the RequestQueue FIFO queue."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from bananamilkshakes.runtime.request_queue import RequestQueue


def test_init_empty():
    q = RequestQueue()
    assert len(q) == 0
    assert q.dequeue() is None
    assert q.remove("any") is False


def test_enqueue_string():
    q = RequestQueue()
    q.enqueue("id1")
    assert len(q) == 1
    assert q.dequeue() == "id1"
    assert len(q) == 0


def test_enqueue_duplicate_raises():
    q = RequestQueue()
    q.enqueue("dup")
    with pytest.raises(ValueError, match="Duplicate"):
        q.enqueue("dup")
    with pytest.raises(ValueError, match="Empty"):
        q.enqueue("")


def test_enqueue_non_string_raises():
    q = RequestQueue()
    with pytest.raises(TypeError, match="request_id must be a string"):
        q.enqueue(123)


def test_dequeue_empty():
    q = RequestQueue()
    assert q.dequeue() is None


def test_dequeue_removes_and_returns():
    q = RequestQueue()
    q.enqueue("first")
    q.enqueue("second")
    assert q.dequeue() == "first"
    assert q.dequeue() == "second"
    assert q.dequeue() is None


def test_remove_existing():
    q = RequestQueue()
    q.enqueue("a")
    q.enqueue("b")
    assert q.remove("a") is True
    assert q.remove("c") is False
    # order preserved: remaining should be ["b"]
    assert q.dequeue() == "b"
    assert q.dequeue() is None


def test_remove_nonexistent():
    q = RequestQueue()
    assert q.remove("missing") is False


def test_snapshot_immutable_tuple():
    q = RequestQueue()
    q.enqueue("x")
    q.enqueue("y")
    snap = q.snapshot()
    assert isinstance(snap, tuple)
    assert snap == ("x", "y")
    # snapshot should not be modified via queue operations
    q.enqueue("z")
    assert q.snapshot() == ("x", "y", "z")


def test_concurrent_enqueue_dequeue():
    q = RequestQueue()

    def enqueue_worker():
        for i in range(5):
            try:
                q.enqueue(str(i))
            except ValueError:
                pass  # should not happen

    def dequeue_worker():
        for _ in range(5):
            q.dequeue()

    threads = [threading.Thread(target=enqueue_worker) for _ in range(1)]
    threads += [threading.Thread(target=dequeue_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(q) == 0


def test_remove_preserves_order():
    q = RequestQueue()
    q.enqueue("a")
    q.enqueue("b")
    q.remove("b")
    # remaining order should still be ["a"]
    assert q.dequeue() == "a"
    assert q.dequeue() is None


def test_remove_idempotent():
    q = RequestQueue()
    q.enqueue("only")
    assert q.remove("only") is True
    assert q.remove("only") is False


def test_remove_after_dequeue():
    q = RequestQueue()
    q.enqueue("x")
    assert q.dequeue() == "x"
    assert q.remove("x") is True
    assert q.dequeue() is None


def test_instances_have_independent_ids_and_snapshots():
    first = RequestQueue()
    second = RequestQueue()
    first.enqueue("same")
    second.enqueue("same")
    first_snapshot = first.snapshot()
    second_snapshot = second.snapshot()

    assert first_snapshot == second_snapshot == ("same",)
    first.dequeue()
    assert first.snapshot() == ()
    assert second.snapshot() == ("same",)
    assert first.remove("same") is True
    assert first.enqueue("same") is None
    assert second.remove("same") is True


def test_concurrent_duplicate_enqueue_has_one_winner():
    queue = RequestQueue()
    gate = threading.Barrier(17)

    def enqueue_same_id():
        gate.wait(timeout=2)
        try:
            queue.enqueue("shared")
            return "enqueued"
        except ValueError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(enqueue_same_id) for _ in range(16)]
        gate.wait(timeout=2)
        outcomes = [future.result(timeout=3) for future in futures]

    assert outcomes.count("enqueued") == 1
    assert outcomes.count("duplicate") == 15
    assert queue.snapshot() == ("shared",)
    assert queue.dequeue() == "shared"
    assert queue.remove("shared") is True


def test_concurrent_producers_and_consumers_preserve_every_fifo_item():
    queue = RequestQueue()
    producer_count = 6
    items_per_producer = 80
    start = threading.Barrier(producer_count + 3)
    producers_done = threading.Event()
    consumed = []
    consumed_lock = threading.Lock()

    def produce(producer):
        start.wait(timeout=3)
        for index in range(items_per_producer):
            queue.enqueue(f"{producer}:{index}")

    def consume():
        start.wait(timeout=3)
        local = []
        while not producers_done.is_set() or len(queue):
            item = queue.dequeue()
            if item is not None:
                local.append(item)
        with consumed_lock:
            consumed.extend(local)

    with ThreadPoolExecutor(max_workers=producer_count + 2) as pool:
        consumer_futures = [pool.submit(consume) for _ in range(2)]
        producer_futures = [
            pool.submit(produce, producer) for producer in range(producer_count)
        ]
        start.wait(timeout=3)
        for future in producer_futures:
            future.result(timeout=5)
        producers_done.set()
        for future in consumer_futures:
            future.result(timeout=5)

    expected = {
        f"{producer}:{index}"
        for producer in range(producer_count)
        for index in range(items_per_producer)
    }
    assert len(consumed) == len(expected)
    assert set(consumed) == expected
    assert queue.snapshot() == ()
    assert len(queue) == 0
    # Dequeue releases FIFO membership but intentionally reserves the request ID
    # until its completion path explicitly calls remove().
    with pytest.raises(ValueError, match="Duplicate"):
        queue.enqueue(consumed[0])
    assert queue.remove(consumed[0]) is True
    queue.enqueue(consumed[0])


def test_concurrent_remove_has_one_winner_and_preserves_neighbors():
    queue = RequestQueue()
    for request_id in ("left", "target", "right"):
        queue.enqueue(request_id)
    gate = threading.Barrier(17)

    def remove_target():
        gate.wait(timeout=2)
        return queue.remove("target")

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(remove_target) for _ in range(16)]
        gate.wait(timeout=2)
        outcomes = [future.result(timeout=3) for future in futures]

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 15
    assert queue.snapshot() == ("left", "right")
    assert queue.dequeue() == "left"
    assert queue.dequeue() == "right"
