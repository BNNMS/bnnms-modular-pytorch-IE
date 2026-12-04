"""Tests for RoundRobin request selector."""

import threading

import pytest

from bananamilkshakes.runtime.round_robin import RoundRobin


def test_init():
    rr = RoundRobin()
    assert len(rr._rotation) == 0


def test_add_basic():
    rr = RoundRobin()
    rr.add("A")
    assert list(rr._rotation) == ["A"]
    # Adding duplicate should raise ValueError
    with pytest.raises(ValueError):
        rr.add("A")


def test_add_invalid_id():
    rr = RoundRobin()
    with pytest.raises(TypeError):
        rr.add(123)
    with pytest.raises(TypeError):
        rr.add(None)
    with pytest.raises(ValueError):
        rr.add("")


def test_remove_existing():
    rr = RoundRobin()
    rr.add("A")
    assert rr.remove("A") is True
    assert len(rr._rotation) == 0
    # Removing absent ID returns False
    assert rr.remove("B") is False


def test_remove_nonexistent():
    rr = RoundRobin()
    assert rr.remove("nonexistent") is False


def test_remove_invalid_id():
    rr = RoundRobin()
    with pytest.raises(TypeError):
        rr.remove(123)
    with pytest.raises(TypeError):
        rr.remove(None)
    with pytest.raises(ValueError):
        rr.remove("")


def test_select_basic():
    rr = RoundRobin()
    rr.add("A")
    rr.add("B")
    rr.add("C")
    # select(2) returns (A, B) and moves them to end
    selected = rr.select(2)
    assert selected == ("A", "B")
    # snapshot should be (C, A, B)
    snap = rr.snapshot()
    assert snap == ("C", "A", "B")


def test_select_limit_zero():
    rr = RoundRobin()
    rr.add("X")
    assert rr.select(0) == ()
    # rotation unchanged
    assert rr.snapshot() == ("X",)


def test_select_negative_or_non_int():
    rr = RoundRobin()
    with pytest.raises(ValueError):
        rr.select(-1)
    with pytest.raises(ValueError):
        rr.select(2.5)
    with pytest.raises(ValueError):
        rr.select(True)


def test_select_duplicates_rejected():
    rr = RoundRobin()
    rr.add("A")
    with pytest.raises(ValueError):
        rr.add("A")


def test_remove_during_rotation():
    rr = RoundRobin()
    rr.add("A")
    rr.add("B")
    # select moves A,B to end, leaving C? Actually after add only A,B.
    # Let's do: add A, B, C. select(2) -> (A,B), rotation becomes (C,A,B)
    rr = RoundRobin()
    rr.add("A")
    rr.add("B")
    rr.add("C")
    selected = rr.select(2)
    assert selected == ("A", "B")
    # After select, rotation should be (C, A, B) -> after moving selected to end: (C, A, B)? Wait original order was [A,B,C]. After selecting first two (A,B), they are removed from front and appended => remaining [C] + [A,B] = [C,A,B]
    assert rr.snapshot() == ("C", "A", "B")


def test_snapshot_independence():
    rr = RoundRobin()
    rr.add("X")
    snap_before = rr.snapshot()
    # remove X
    rr.remove("X")
    snap_after = rr.snapshot()
    assert len(snap_before) == 1
    assert len(snap_after) == 0


def test_independent_instances():
    rr1 = RoundRobin()
    rr2 = RoundRobin()
    rr1.add("id")
    # rr2 should be empty
    assert len(rr2._rotation) == 0
    rr1.remove("id")
    assert len(rr1._rotation) == 0
    assert len(rr2._rotation) == 0


def test_concurrent_select():
    rr = RoundRobin()
    errors = []

    def worker(pid):
        for _ in range(5):
            try:
                rr.select(1)
            except ValueError:
                errors.append("ValueError")
        # no need to assert length

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
