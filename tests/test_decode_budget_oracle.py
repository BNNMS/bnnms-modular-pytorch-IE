"""Deterministic reference function for decode budget allocation."""

import pytest


def allocate_decode_budget(ready_ids: tuple[str, ...], budget: int) -> tuple[str, ...]:
    """Return the first ``min(budget, len(ready_ids))`` IDs in input order.

    Every selected ID receives one decode step. A zero budget or empty input
    returns an empty tuple. ``ready_ids`` must be a tuple of unique, non-empty
    strings, and ``budget`` must be a non-negative integer other than bool.

    All inputs are validated before any result is returned, even when the
    budget is zero, and the input is never mutated.

    Raises:
        ValueError: If budget is not a non-negative integer (including bool),
            if ``ready_ids`` is not a tuple, if an ID is not a string or is
            empty, or if IDs are duplicated.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    if not isinstance(ready_ids, tuple):
        raise ValueError("ready_ids must be a tuple")  # noqa: TRY004 - contract requires ValueError, not TypeError
    for request_id in ready_ids:
        if not isinstance(request_id, str):
            raise ValueError("each ID in ready_ids must be a string")  # noqa: TRY004 - contract requires ValueError, not TypeError
        if request_id == "":
            raise ValueError("each ID in ready_ids must be non-empty")
    if len(ready_ids) != len(set(ready_ids)):
        raise ValueError("duplicate IDs are not allowed in ready_ids")
    return tuple(ready_ids[: min(budget, len(ready_ids))])


def test_allocate_decode_budget_zero():
    # Zero budget returns empty regardless of ready_ids content.
    assert allocate_decode_budget((), 0) == ()
    assert allocate_decode_budget(("a",), 0) == ()
    # All inputs are still validated when the budget is zero.
    for bad in (
        ("a", "a"),  # duplicate
        ("",),  # empty string
        (123,),  # non-string ID
        ["a"],  # not a tuple
    ):
        with pytest.raises(ValueError):
            allocate_decode_budget(bad, 0)


def test_allocate_decode_budget_negative():
    with pytest.raises(ValueError):
        allocate_decode_budget(("a",), -1)


def test_allocate_decode_budget_non_integer_and_boolean():
    for budget in (1.5, True, False, "1"):
        with pytest.raises(ValueError):
            allocate_decode_budget(("a"), budget)


def test_allocate_decode_budget_non_tuple():
    for bad in (["a"], "a", 1, {"a"}):
        with pytest.raises(ValueError):
            allocate_decode_budget(bad, 2)


def test_allocate_decode_budget_invalid_elements():
    for bad_id in (123, 1.0, None, b"a"):
        with pytest.raises(ValueError):
            allocate_decode_budget((bad_id,), 1)
    with pytest.raises(ValueError):
        allocate_decode_budget(("",), 1)


def test_allocate_decode_budget_duplicates():
    with pytest.raises(ValueError):
        allocate_decode_budget(("a", "a"), 1)
    with pytest.raises(ValueError):
        allocate_decode_budget(("a", "b", "a"), 5)


def test_allocate_decode_budget_order_and_limit():
    ready_ids = ("R0", "R1", "R2", "R3", "R4")
    assert allocate_decode_budget(ready_ids, 2) == ("R0", "R1")
    assert allocate_decode_budget(ready_ids, 5) == ready_ids
    assert allocate_decode_budget(ready_ids, 10) == ready_ids
    # Budget larger than the number of IDs still returns all IDs in order.
    assert allocate_decode_budget(ready_ids, 1_000) == ready_ids
    # Empty input with a valid budget returns an empty tuple.
    assert allocate_decode_budget((), 3) == ()
    assert allocate_decode_budget(("only",), 99) == ("only",)


def test_allocate_decode_budget_does_not_mutate():
    ready_ids = ("R0", "R1", "R2")
    snapshot = ready_ids
    result = allocate_decode_budget(ready_ids, 2)
    assert ready_ids is snapshot
    assert result == ("R0", "R1")


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
