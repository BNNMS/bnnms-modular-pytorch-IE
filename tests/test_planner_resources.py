"""Synthetic, allocation-free planner resource and cache topology checks."""

import copy
import json

import pytest

from bananamilkshakes.core.bitnet_planning import bitnet_resource_estimate
from bananamilkshakes.runtime.execution_planner import resource_estimate

SHAPE = {"input_rows": 1, "input_width": 8, "output_width": 8}
CANDIDATE = {"backend": "packed-avx2-threaded", "native_threads": 2, "torch_threads": 1}


def cache(level, size, cpus, line=64, kind="unified"):
    return {
        "level": level,
        "size_bytes": size,
        "shared_cpus": cpus,
        "line_bytes": line,
        "type": kind,
    }


def estimate(cpu=None, descriptor=None, candidate=None, **kwargs):
    return bitnet_resource_estimate(
        descriptor or SHAPE, candidate or CANDIDATE, cpu or {}, **kwargs
    )


def test_unknown_topology_is_unknown_and_serializable():
    result = estimate()
    assert result["cache_fit_estimate"] is None
    assert result["l1_cache_fit_estimate"] is None
    assert result["constraints_satisfied"] is None
    assert result["cache_instances"] == []
    assert result["cache_fit_is_residency_guarantee"] is False
    json.dumps(result, allow_nan=False)


def test_affinity_excludes_unreachable_and_instruction_caches():
    cpu = {
        "logical_processors_available": [2, 3],
        "caches": [
            cache(1, 1024, [2, 3], kind="data"),
            cache(1, 1, [2, 3], kind="instruction"),
            cache(2, 2048, [2, 3]),
            cache(3, 4096, [2, 3]),
            cache(3, 999999, [0, 1]),
        ],
    }
    original = copy.deepcopy(cpu)
    result = estimate(cpu)
    assert result["l1_data_bytes_instance"] == 1024
    assert result["l2_bytes_instance"] == 2048
    assert result["shared_l3_bytes_instance"] == 4096
    assert result["last_level_cache_level"] == 3
    assert len(result["cache_instances"]) == 3
    assert result["cache_fit_estimate"] is True
    assert cpu == original


def test_cache_instances_are_not_summed_and_partial_coverage_is_unknown():
    cpu = {
        "logical_processors_available": [0, 1],
        "caches": [
            cache(3, 256, [0]),
            cache(3, 8192, [1]),
        ],
    }
    result = estimate(cpu)
    assert result["shared_l3_bytes_instance"] == 256
    assert result["cache_fit_estimate"] is False
    cpu["caches"].pop(0)
    assert estimate(cpu)["cache_fit_estimate"] is None


def test_sharing_uses_affinity_and_larger_sequential_thread_pool():
    cpu = {
        "logical_processors_available": [0, 1, 2, 3],
        "caches": [cache(2, 1024, [0, 1, 2, 3])],
    }
    result = estimate(
        cpu, candidate=CANDIDATE | {"native_threads": 1, "torch_threads": 4}
    )
    instance = result["cache_instances"][0]
    assert instance["possible_worker_sharers"] == 4
    assert instance["bytes_per_worker_estimate"] == 256
    assert instance["fits_instance_estimate"] is True
    assert instance["fits_worker_share_estimate"] is False
    assert result["cache_fit_estimate"] is False
    cpu["logical_processors_available"] = [0]
    assert estimate(cpu)["cache_instances"][0]["possible_worker_sharers"] == 1


def test_cache_lines_round_payloads_and_duplicate_instances_do_not_add_capacity():
    item = cache(3, 240, [0])
    cpu = {"logical_processors_available": [0], "caches": [item, dict(item)]}
    result = estimate(cpu, candidate=CANDIDATE | {"native_threads": 1})
    instance = result["cache_instances"][0]
    assert result["working_set_bytes_estimate"] == 208
    assert instance["working_set_line_bytes_estimate"] == 320
    assert instance["fits_instance_estimate"] is False
    assert len(result["cache_instances"]) == 1
    assert result["cache_fit_estimate"] is False


def test_missing_sharing_and_invalid_metadata_never_claim_fit():
    cpu = {
        "logical_processors_available": [0],
        "caches": [
            cache(3, 4096, None, line=0),
            cache(2, True, [0]),
            cache(1, -1, [0]),
            None,
        ],
    }
    result = estimate(cpu)
    assert result["cache_fit_estimate"] is None
    assert result["cache_instances"][0]["line_bytes"] is None
    assert result["cache_instances"][0]["possible_worker_sharers"] is None


def test_projection_tail_and_resident_floor_are_counted_once():
    result = estimate(descriptor=SHAPE | {"output_width": 7}, resident_model_bytes=1000)
    assert result["packed_projection_bytes_estimate"] == 16
    assert (
        result["required_process_bytes_estimate"]
        == 1000 + result["workspace_bytes_estimate"]
    )
    result = estimate(resident_model_bytes=0)
    assert (
        result["required_process_bytes_estimate"]
        == 16 + result["workspace_bytes_estimate"]
    )


def test_descriptor_workspace_and_memory_constraints_gate_existing_provider():
    descriptor = SHAPE | {
        "workspace_bytes_estimate": 1024,
        "resident_model_bytes": 2048,
        "memory_limit_bytes": 3072,
        "workspace_limit_bytes": 1024,
    }
    result = estimate(descriptor=descriptor)
    assert result["required_process_bytes_estimate"] == 3072
    assert result["constraints_satisfied"] is True
    assert result["fits_reported_process_limit"] is True
    result = estimate(descriptor=descriptor | {"workspace_limit_bytes": 1023})
    assert result["fits_memory_limit"] is True
    assert result["fits_workspace_limit"] is False
    assert result["fits_reported_process_limit"] is False
    result = estimate({"memory_limits": {"cgroup_v2": 3000}}, descriptor)
    assert result["process_memory_limit_bytes"] == 3000
    assert result["fits_reported_process_limit"] is False


def test_zero_limit_is_real_but_boolean_and_invalid_reported_limits_are_ignored():
    assert (
        estimate({"memory_limits": {"cgroup_v2": 0}})["fits_reported_process_limit"]
        is False
    )
    result = estimate(
        {"memory_limits": {"bad": True, "unlimited": "max", "negative": -1}}
    )
    assert result["process_memory_limit_bytes"] is None
    assert (
        estimate(descriptor=SHAPE | {"workspace_limit_bytes": 0})[
            "constraints_satisfied"
        ]
        is False
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("input_rows", 0),
        ("input_width", True),
        ("output_width", -1),
        ("workspace_limit_bytes", -1),
        ("memory_limit_bytes", True),
        ("workspace_bytes_estimate", "100"),
        ("resident_model_bytes", -1),
    ],
)
def test_invalid_descriptor_bytes_and_dimensions_are_rejected(key, value):
    with pytest.raises(ValueError):
        estimate(descriptor=SHAPE | {key: value})


def test_reference_and_lut_backend_specific_storage_is_conservative():
    packed = estimate()
    reference = estimate(candidate=CANDIDATE | {"backend": "reference"})
    assert (
        reference["workspace_bytes_estimate"]
        == packed["workspace_bytes_estimate"] + 128
    )
    shared = estimate(candidate=CANDIDATE | {"backend": "packed-lut-shared-threaded"})
    indexed = estimate(
        candidate=CANDIDATE | {"backend": "packed-lut-preindexed-threaded"}
    )
    assert (
        shared["workspace_bytes_estimate"]
        == packed["workspace_bytes_estimate"] + 3 * 27 * 8
    )
    assert indexed["derived_weight_bytes_estimate"] == 8 * 3
    assert (
        indexed["required_process_bytes_estimate"]
        == shared["required_process_bytes_estimate"] + 24
    )
    assert not any("tile" in key for key in indexed)


@pytest.mark.parametrize("affinity", [None, [], [True], ["0"]])
def test_unknown_or_invalid_affinity_cannot_establish_cache_fit(affinity):
    result = estimate(
        {"logical_processors_available": affinity, "caches": [cache(3, 4096, [0])]}
    )
    assert result["cache_fit_estimate"] is None


def test_last_level_cache_can_be_l2_or_l4_without_summing_instances():
    cpu = {"logical_processors_available": [0], "caches": [cache(2, 1024, [0])]}
    assert estimate(cpu)["last_level_cache_level"] == 2
    cpu["caches"].append(cache(4, 2048, [0]))
    result = estimate(cpu)
    assert result["last_level_cache_level"] == 4
    assert result["last_level_cache_bytes_instance"] == 2048


def test_larger_descriptors_and_worker_counts_do_not_shrink_resource_estimates():
    base = estimate()
    for descriptor, candidate in (
        (SHAPE | {"input_rows": 2}, CANDIDATE),
        (SHAPE | {"input_width": 16}, CANDIDATE),
        (SHAPE | {"output_width": 16}, CANDIDATE),
        (SHAPE, CANDIDATE | {"native_threads": 4}),
    ):
        result = estimate(descriptor=descriptor, candidate=candidate)
        for key in (
            "workspace_bytes_estimate",
            "required_process_bytes_estimate",
            "working_set_bytes_estimate",
        ):
            assert result[key] >= base[key]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resident_model_bytes": -1},
        {"candidate": CANDIDATE | {"native_threads": 0}},
        {"candidate": CANDIDATE | {"torch_threads": True}},
    ],
)
def test_invalid_resident_bytes_or_threads_are_rejected(kwargs):
    with pytest.raises(ValueError):
        estimate(**kwargs)


def test_private_l2_requires_one_core_not_an_assumed_smt_width():
    cpu = {"logical_processors_available": [0, 1], "caches": [cache(2, 1024, [0, 1])]}
    assert estimate(cpu)["private_l2_bytes"] is None
    cpu["processors"] = {
        "0": {"package": "0", "core": "0"},
        "1": {"package": "0", "core": "1"},
    }
    assert estimate(cpu)["private_l2_bytes"] is None
    cpu["processors"]["1"]["core"] = "0"
    assert estimate(cpu)["private_l2_bytes"] == 1024


def test_generic_resource_estimates_do_not_assume_any_architecture_or_backend():
    descriptor = {
        "architecture": "synthetic-dense",
        "weight_representation": "opaque-fp32",
        "weight_bytes_estimate": 400,
        "activation_bytes_estimate": 48,
        "workspace_bytes_estimate": 64,
        "derived_weight_bytes_estimate": 20,
        "memory_limit_bytes": 1000,
    }
    original = dict(descriptor)
    for backend in ("opaque", "reference", "packed-lut-preindexed-threaded"):
        result = resource_estimate(descriptor, CANDIDATE | {"backend": backend}, {})
        assert result["projection_bytes_estimate"] == 400
        assert result["activation_bytes_estimate"] == 48
        assert result["workspace_bytes_estimate"] == 64
        assert result["required_process_bytes_estimate"] == 484
        assert result["working_set_bytes_estimate"] == 532
        assert "packed_projection_bytes_estimate" not in result
        assert result["constraints_satisfied"] is True
    assert descriptor == original


@pytest.mark.parametrize(
    "key",
    ["weight_bytes_estimate", "activation_bytes_estimate", "workspace_bytes_estimate"],
)
def test_generic_resource_estimates_require_explicit_provider_payloads(key):
    descriptor = {
        "weight_bytes_estimate": 1,
        "activation_bytes_estimate": 1,
        "workspace_bytes_estimate": 1,
    }
    descriptor.pop(key)
    with pytest.raises(ValueError, match="Provider must supply"):
        resource_estimate(descriptor, CANDIDATE, {})
