"""Architecture boundary checks using only synthetic workload metadata."""

import inspect
import json
from dataclasses import FrozenInstanceError

import pytest

from bananamilkshakes.core.bitnet_planning import eligible_configurations
from bananamilkshakes.runtime import execution_planner
from bananamilkshakes.runtime.execution_planner import WorkloadDescriptor, workload_id


def test_generic_descriptor_supports_non_bitnet_provider_and_json_round_trip():
    descriptor = WorkloadDescriptor(
        architecture="synthetic-transformer",
        operator_family="dense_projection",
        weight_representation="float32",
        layout_version=1,
        input_width=8,
        output_width=12,
        activation_representation="float32",
        accumulation="float32",
        input_rows=1,
        input_row_class="up_to_1",
        phase="decode",
    )
    value = descriptor.to_dict()
    assert json.loads(json.dumps(value)) == value
    assert workload_id(value) == workload_id(value | {"architecture": "other"})
    value["input_rows"] = 2
    assert descriptor.input_rows == 1
    with pytest.raises(FrozenInstanceError):
        descriptor.input_rows = 2


def test_runtime_does_not_own_bitnet_candidate_or_module_discovery_policy():
    source = inspect.getsource(execution_planner)
    for name in (
        "bitnet_workloads",
        "candidate_configurations",
        "eligible_configurations",
        "_isa_supported",
        "BitLinear",
    ):
        assert name not in source


def test_provider_requires_os_vector_state_and_keeps_experimental_unqualified():
    cpu = {
        "logical_processors_available": [0, 1],
        "runtime_isa": ["avx2", "avx512f", "avx512_vnni"],
        "vector_state": {},
    }
    assert {item["backend"] for item in eligible_configurations(cpu)} == {
        "reference",
        "packed-scalar",
    }
    cpu["vector_state"] = {
        "avx_os_state": "supported",
        "avx512_os_state": "supported",
    }
    candidates = eligible_configurations(cpu, experimental=True)
    experimental = next(
        item for item in candidates if item["backend"] == "packed-avx512-threaded"
    )
    assert experimental["experimentally_available"]
    assert not experimental["numerically_qualified"]
    assert not experimental["eligible_for_selection"]
