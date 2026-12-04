import os

import pytest
from cpu_affinity import (
    apply_cpu_affinity,
    cpu_topology,
    native_worker_affinities,
    parse_cpu_list,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0-3", [0, 1, 2, 3]),
        ("0,2,4,6", [0, 2, 4, 6]),
        ("0-3,8-11", list(range(4)) + list(range(8, 12))),
    ],
)
def test_cpu_affinity_expression(value, expected):
    assert parse_cpu_list(value) == expected


@pytest.mark.parametrize("value", ["", "1-0", "1,,2", "-1", "1-x"])
def test_invalid_cpu_affinity_expression(value):
    with pytest.raises(ValueError):
        parse_cpu_list(value)


def test_topology_and_inherited_affinity_are_reported():
    topology = cpu_topology()
    assert topology["available_cpus"]
    assert set(topology["available_cpus"]) == set(topology["cpus"])
    assert apply_cpu_affinity(None) == topology["available_cpus"]
    assert native_worker_affinities([]) == {}


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") and os.name != "nt",
    reason="Native affinity API unavailable on this platform",
)
def test_affinity_selection_rejects_unavailable_cpu_and_restores_process():
    previous = cpu_topology()["available_cpus"]
    try:
        with pytest.raises(ValueError, match="unavailable"):
            apply_cpu_affinity(str(max(previous) + 100))
        selected = min(previous)
        assert apply_cpu_affinity(str(selected)) == [selected]
    finally:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, previous)
        else:
            apply_cpu_affinity(",".join(map(str, previous)))
