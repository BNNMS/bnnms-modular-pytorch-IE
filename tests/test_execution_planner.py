from pathlib import Path
from types import SimpleNamespace

from scripts.bitnet_planning import profile_jobs, resolve_plans

from bananamilkshakes.core.bitnet_planning import (
    bitnet_workloads,
    candidate_configurations,
)
from bananamilkshakes.runtime.execution_planner import (
    choose_candidate,
    workload_id,
)
from bananamilkshakes.runtime.hardware_profile import HardwareProfileManager


class BitLinear:
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features


class _Model:
    architecture = "bitnet-b1.58-v1"
    config = SimpleNamespace(hidden_size=8)

    def __init__(self):
        self.layers = [BitLinear(8, 8), BitLinear(8, 16)]

    def modules(self):
        return iter(self.layers)


def _measurement(latency, shape, backend="packed-avx2-threaded"):
    return {
        "backend": backend,
        "correctness_check": "reference_self_consistency"
        if backend == "reference"
        else "exact_integer_accumulators_against_packed_scalar",
        "shape_class": {
            "tokens": shape["input_rows"],
            "input_width": shape["input_width"],
            "output_width": shape["output_width"],
        },
        "warm_samples_seconds": [latency] * 5,
        "setup_seconds": 0.001,
    }


def _session_fixture(manager, model, phase_costs, *, setup=0.01, noisy=()):
    profile = {
        "hardware": {
            "hardware_fingerprint": "fixture-machine",
            "cpu_environment_fingerprint": "fixture-cpu",
            "cpu": {
                "logical_processors_available": [0, 1],
                "physical_cores_available": 2,
                "runtime_isa": ["avx2"],
                "vector_state": {"avx_os_state": "supported"},
            },
        },
        "software_fingerprint": "fixture-software",
    }
    configs = (
        ("reference", 1, 1),
        ("packed-avx2-threaded", 1, 1),
        ("packed-avx2-threaded", 2, 1),
    )
    for identifier, descriptor in bitnet_workloads(model, 8):
        for config in configs:
            backend, native_threads, torch_threads = config
            key = (
                f"ie021:{identifier}:{backend}:n{native_threads}:t{torch_threads}"
                ":i1:layout1:v1"
            )
            latency = phase_costs.get((descriptor["phase"], config))
            if latency is None:
                continue
            measurement = _measurement(latency, descriptor, backend) | {
                "setup_seconds": setup
            }
            if (descriptor["phase"], config) in noisy:
                measurement["warm_samples_seconds"] = [
                    latency * factor for factor in (0.8, 0.9, 1.0, 1.3, 1.5)
                ]
            manager.store.update(
                "kernels",
                lambda old, key=key, descriptor=descriptor, identifier=identifier, measurement=measurement: {
                    "records": old.get("records", {})
                    | {
                        key: {
                            "status": "completed",
                            "measurement": measurement,
                            "dependencies": {
                                "hardware_fingerprint": "fixture-machine",
                                "software_fingerprint": "fixture-software",
                                "cpu_environment_fingerprint": "fixture-cpu",
                                "workload_id": identifier,
                                "workload_schema_version": 1,
                                "kernel_fingerprint": "fixture-kernel",
                                "native_build_cache_present": True,
                            },
                        }
                    }
                },
            )
    return profile


def _conflicting_phase_costs():
    reference = ("reference", 1, 1)
    prefill_winner = ("packed-avx2-threaded", 1, 1)
    decode_winner = ("packed-avx2-threaded", 2, 1)
    return {
        ("prefill", reference): 0.1,
        ("decode", reference): 0.1,
        ("prefill", prefill_winner): 0.01,
        ("decode", prefill_winner): 0.02,
        ("prefill", decode_winner): 0.02,
        ("decode", decode_winner): 0.005,
    }


def test_candidate_set_respects_isa_and_affinity_without_experimental_backends():
    cpu = {
        "logical_processors_available": [2, 4],
        "runtime_isa": ["avx2", "avx512f"],
        "vector_state": {"avx_os_state": "supported"},
    }
    candidates = candidate_configurations(cpu)
    assert {item["backend"] for item in candidates} == {
        "reference",
        "packed-scalar",
        "packed-avx2-threaded",
    }
    assert {
        item["native_threads"]
        for item in candidates
        if item["backend"] == "packed-avx2-threaded"
    } == {1, 2}
    assert {item["torch_threads"] for item in candidates} == {1, 2}


def test_profile_jobs_prioritize_complete_baseline_and_mark_explicit_resume(tmp_path):
    hardware = {
        "cpu_environment_fingerprint": "affinity-a",
        "cpu": {
            "logical_processors_available": [0, 1],
            "physical_cores_available": 2,
            "runtime_isa": ["avx2"],
            "vector_state": {"avx_os_state": "supported"},
        },
        "memory": {"limits": None},
    }
    model = _Model()
    first = profile_jobs(
        Path(__file__).resolve().parents[1], hardware, model, 8, resume=True
    )
    second = profile_jobs(
        Path(__file__).resolve().parents[1], hardware, model, 8, resume=True
    )
    assert [job["key"] for job in first] == [job["key"] for job in second]
    assert len(first) == 4 * 7
    assert all(job["retry_when_budget_available"] for job in first)
    assert all(":reference:n1:t1:" in job["key"] for job in first[:4])
    assert all(":reference:n1:t2:" in job["key"] for job in first[4:8])
    assert all(":packed-avx2-threaded:n2:t1:" in job["key"] for job in first[8:12])


def test_kernel_workload_id_reuses_compatible_shapes_across_architectures():
    first = _Model()
    second = _Model()
    second.architecture = "another-compatible-architecture"
    first_workloads = bitnet_workloads(first, 9)
    second_workloads = bitnet_workloads(second, 9)
    assert [identifier for identifier, _ in first_workloads] == [
        identifier for identifier, _ in second_workloads
    ]


def test_scoring_requires_five_samples_and_conservative_improvement():
    winner, reason = choose_candidate(
        [
            {
                "status": "completed",
                "candidate": {"backend": "reference"},
                "measurement": {"warm_samples_seconds": [1] * 5},
            },
            {
                "status": "completed",
                "candidate": {"backend": "packed-scalar"},
                "measurement": {"warm_samples_seconds": [1] * 5},
            },
            {
                "status": "completed",
                "candidate": {"backend": "packed-avx2-threaded"},
                "measurement": {"warm_samples_seconds": [0.95] * 5},
            },
        ]
    )
    assert winner is None
    assert reason["reason"] == "improvement_below_conservative_margin"
    winner, _ = choose_candidate(
        [
            {
                "status": "completed",
                "candidate": {"backend": "reference"},
                "measurement": {"warm_samples_seconds": [2] * 5},
            },
            {
                "status": "completed",
                "candidate": {"backend": "packed-scalar"},
                "measurement": {"warm_samples_seconds": [1] * 5},
            },
            {
                "status": "completed",
                "candidate": {"backend": "packed-avx2-threaded"},
                "measurement": {"warm_samples_seconds": [0.8] * 5},
            },
        ]
    )
    assert winner["candidate"]["backend"] == "packed-avx2-threaded"


def test_plan_uses_exact_shape_records_and_reuses_compatible_plan(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    profile = {
        "hardware": {
            "hardware_fingerprint": "machine-a",
            "cpu_environment_fingerprint": "cpu-affinity-a",
            "cpu": {
                "logical_processors_available": [0, 1],
                "runtime_isa": ["avx2"],
                "vector_state": {"avx_os_state": "supported"},
            },
        },
        "software_fingerprint": "software-a",
    }
    for _, descriptor in bitnet_workloads(model, 9):
        for backend, workers, latency in (
            ("reference", 1, 2.0),
            ("packed-scalar", 1, 1.0),
            ("packed-avx2-threaded", 1, 0.7),
            ("packed-avx2-threaded", 2, 0.7),
        ):
            identifier = workload_id(descriptor)
            key = f"ie021:{identifier}:{backend}:n{workers}:t1:i1:layout1:v1"
            manager.store.update(
                "kernels",
                lambda old, key=key, descriptor=descriptor, latency=latency, identifier=identifier, backend=backend: {
                    "records": old.get("records", {})
                    | {
                        key: {
                            "status": "completed",
                            "measurement": _measurement(latency, descriptor, backend),
                            "dependencies": {
                                "hardware_fingerprint": "machine-a",
                                "software_fingerprint": "software-a",
                                "cpu_environment_fingerprint": "cpu-affinity-a",
                                "workload_id": identifier,
                                "workload_schema_version": 1,
                                "kernel_fingerprint": "fixture-kernel",
                                "native_build_cache_present": False,
                            },
                        }
                    }
                },
            )
    result = resolve_plans(manager, profile, model, 9)
    assert result["status"] == "optimized"
    assert result["configuration"]["backend"] == "packed-avx2-threaded"
    again = resolve_plans(manager, profile, model, 9)
    assert again["status"] == "optimized"
    assert again["compatible_plans_reused"] == 1
    plans, _ = manager.read_execution_plans()
    assert len(plans) == 1
    first_plan = next(iter(plans.values()))["candidate"]["decision"]
    assert first_plan["baseline"]["configuration"]["backend"] == "reference"
    assert first_plan["evidence"]
    baseline_ref = next(key for key in first_plan["evidence"] if ":reference:" in key)
    original, _ = manager.store.read("kernels")
    original_record = original["records"][baseline_ref]
    manager.store.update(
        "kernels",
        lambda old: {
            "records": old["records"]
            | {
                baseline_ref: original_record
                | {
                    "measurement": original_record["measurement"]
                    | {"warm_samples_seconds": [0.1] * 5}
                }
            }
        },
    )
    changed = resolve_plans(manager, profile, model, 9)
    assert changed["compatible_plans_reused"] == 0
    manager.store.update(
        "kernels",
        lambda old: {"records": old["records"] | {baseline_ref: original_record}},
    )
    resolve_plans(manager, profile, model, 9)
    reference = next(
        iter(next(iter(plans.values()))["candidate"]["decision"]["evidence"])
    )
    manager.store.update(
        "kernels",
        lambda old: {
            "records": {
                key: value
                for key, value in old.get("records", {}).items()
                if key != reference
            }
        },
    )
    refreshed = resolve_plans(manager, profile, model, 9)
    assert refreshed["compatible_plans_reused"] == 0


def test_joint_plan_uses_common_configuration_when_phase_winners_differ(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    profile = _session_fixture(manager, model, _conflicting_phase_costs())
    result = resolve_plans(manager, profile, model, 8, generation_tokens=1)
    assert result["status"] == "optimized"
    assert (
        result["phase_recommendations"]["prefill"]["configuration"]["native_threads"]
        == 1
    )
    assert (
        result["phase_recommendations"]["decode"]["configuration"]["native_threads"]
        == 2
    )
    assert result["configuration"]["native_threads"] == 1
    assert result["configuration"]["torch_threads"] == 1


def test_continued_measurements_recompute_previously_insufficient_decision(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    profile = _session_fixture(manager, model, _conflicting_phase_costs())
    kernels, _ = manager.store.read("kernels")
    records = kernels["records"]
    missing = {}
    decode_identifier, _ = next(
        (identifier, descriptor)
        for identifier, descriptor in bitnet_workloads(model, 8)
        if descriptor["phase"] == "decode"
    )
    for workers in (1, 2):
        key = (
            f"ie021:{decode_identifier}:packed-avx2-threaded:n{workers}:t1:i1:"
            "layout1:v1"
        )
        missing[key] = records[key]
    manager.store.update(
        "kernels",
        lambda old, missing=missing: {
            "records": old["records"]
            | {
                key: record | {"status": "not_run_budget_exhausted"}
                for key, record in missing.items()
            }
        },
    )

    incomplete = resolve_plans(manager, profile, model, 8, generation_tokens=1)
    assert incomplete["status"] == "insufficient"
    assert incomplete["coverage"]["completed"] < incomplete["coverage"]["required"]
    assert incomplete["measurement_state_fingerprint"]
    warm_incomplete = resolve_plans(manager, profile, model, 8, generation_tokens=1)
    assert warm_incomplete["compatible_plans_reused"] == 1

    manager.store.update(
        "kernels",
        lambda old, missing=missing: {"records": old["records"] | missing},
    )
    continued = resolve_plans(manager, profile, model, 8, generation_tokens=1)
    assert continued["compatible_plans_reused"] == 0
    assert continued["status"] == "optimized"
    assert continued["configuration"]["backend"] == "packed-avx2-threaded"
    assert continued["configuration"]["native_threads"] == 1
    assert continued["coverage"]["completed"] > incomplete["coverage"]["completed"]
    assert all(
        manager.store.read("kernels")[0]["records"][key] == record
        for key, record in missing.items()
    )


def test_expected_generation_length_changes_joint_choice_and_identity(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    profile = _session_fixture(manager, model, _conflicting_phase_costs())
    short = resolve_plans(manager, profile, model, 8, generation_tokens=1)
    long = resolve_plans(manager, profile, model, 8, generation_tokens=100)
    assert short["configuration"]["native_threads"] == 1
    assert long["configuration"]["native_threads"] == 2
    assert short["assumptions"]["token_producing_decode_steps"] == 0
    assert long["assumptions"]["token_producing_decode_steps"] == 99
    assert long["session_estimate"]["estimated_projection_seconds"] == (
        long["session_estimate"]["one_time_setup_seconds"]
        + long["session_estimate"]["prefill_projection_seconds"]
        + 99 * long["session_estimate"]["decode_step_projection_seconds"]
    )


def test_different_phase_winners_without_a_measured_common_config_fall_back(
    tmp_path,
):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    costs = _conflicting_phase_costs()
    costs.pop(("decode", ("packed-avx2-threaded", 1, 1)))
    costs.pop(("prefill", ("packed-avx2-threaded", 2, 1)))
    profile = _session_fixture(manager, model, costs)
    result = resolve_plans(manager, profile, model, 8, generation_tokens=32)
    assert result["status"] == "insufficient"
    assert result["configuration"] is None
    assert result["coverage"]["completed"] < result["coverage"]["required"]


def test_setup_is_amortized_once_and_generation_first_token_is_prefill(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    profile = _session_fixture(
        manager,
        model,
        _conflicting_phase_costs(),
        setup=0.25,
    )
    one_token = resolve_plans(manager, profile, model, 8, generation_tokens=1)
    assert one_token["session_estimate"]["one_time_setup_seconds"] == 0.25
    assert one_token["session_estimate"]["estimated_projection_seconds"] == (
        0.25
        + one_token["phase_recommendations"]["prefill"]["estimated_projection_seconds"]
    )


def test_noisy_or_missing_setup_measurements_are_not_session_eligible(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    costs = _conflicting_phase_costs()
    noisy_config = ("packed-avx2-threaded", 1, 1)
    profile = _session_fixture(
        manager,
        model,
        costs,
        noisy=(("decode", noisy_config),),
    )
    noisy = resolve_plans(manager, profile, model, 8, generation_tokens=32)
    assert noisy["configuration"]["native_threads"] == 2
    assert any(
        item["status"] == "excessive_variability_or_invalid_samples"
        for item in noisy["candidate_evaluations"]["decode"]
        if item["configuration"]
        == {
            "backend": noisy_config[0],
            "native_threads": noisy_config[1],
            "torch_threads": noisy_config[2],
            "torch_interop_threads": 1,
        }
    )


def test_missing_setup_metadata_rejects_candidate_measurement(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    costs = _conflicting_phase_costs()
    profile = _session_fixture(manager, model, costs)
    kernels, _ = manager.store.read("kernels")
    record_key = next(
        key
        for key, value in kernels["records"].items()
        if ":packed-avx2-threaded:n1:t1:i1:" in key
        and ":prefill:" not in key
        and value["measurement"]["shape_class"]["tokens"] == 1
    )
    record = kernels["records"][record_key]
    measurement = dict(record["measurement"])
    measurement.pop("setup_seconds")
    manager.store.update(
        "kernels",
        lambda old: {
            "records": old["records"]
            | {record_key: record | {"measurement": measurement}}
        },
    )
    result = resolve_plans(manager, profile, model, 8, generation_tokens=32)
    assert result["configuration"]["native_threads"] == 2
    assert any(
        item["status"] == "missing_setup_metadata"
        for item in result["candidate_evaluations"]["decode"]
        if item["configuration"]["backend"] == "packed-avx2-threaded"
        and item["configuration"]["native_threads"] == 1
    )


def test_full_profile_without_meaningful_gain_retains_baseline(tmp_path, monkeypatch):
    import scripts.bitnet_planning as planner

    configs = [
        {
            "backend": "reference",
            "native_threads": 1,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        },
        {
            "backend": "packed-avx2-threaded",
            "native_threads": 1,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        },
        {
            "backend": "packed-avx2-threaded",
            "native_threads": 2,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        },
    ]
    monkeypatch.setattr(planner, "candidate_configurations", lambda _cpu: configs)
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    reference = ("reference", 1, 1)
    worker1 = ("packed-avx2-threaded", 1, 1)
    worker2 = ("packed-avx2-threaded", 2, 1)
    costs = {
        (phase, config): value
        for phase in ("prefill", "decode")
        for config, value in ((reference, 0.1), (worker1, 0.095), (worker2, 0.1))
    }
    profile = _session_fixture(manager, model, costs)
    result = resolve_plans(manager, profile, model, 8, generation_tokens=16)
    assert result["status"] == "baseline_retained"
    assert result["configuration"] is None
    assert result["session_estimate"]["search_complete"] is True
    assert result["coverage"]["completed"] == result["coverage"]["required"]


def test_explicit_constraints_are_authoritative(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    result = resolve_plans(
        manager,
        {"hardware": {"cpu": {"logical_processors_available": [0], "runtime_isa": []}}},
        _Model(),
        4,
        constraints={"backend": "reference"},
    )
    assert result["status"] == "insufficient"


def test_unwritable_plan_storage_keeps_existing_execution_fallback(tmp_path):
    manager = HardwareProfileManager(tmp_path)

    def fail_write(*args, **kwargs):
        raise PermissionError("read-only profile directory")

    manager.store_plan = fail_write
    profile = {
        "hardware": {"cpu": {"logical_processors_available": [0], "runtime_isa": []}}
    }
    result = resolve_plans(manager, profile, _Model(), 4)
    assert result["status"] == "insufficient"
    assert result["configuration"] is None
    assert result["plan_storage_status"] == "unavailable"


def test_saved_plan_cannot_bypass_current_isa_validation(tmp_path):
    manager = HardwareProfileManager(tmp_path)
    model = _Model()
    profile = {
        "hardware": {
            "hardware_fingerprint": "machine-a",
            "cpu_environment_fingerprint": "cpu-a",
            "cpu": {"logical_processors_available": [0], "runtime_isa": []},
        },
        "software_fingerprint": "software-a",
    }
    from bananamilkshakes.runtime.execution_planner import (
        PLANNING_POLICY_VERSION,
    )

    dependencies = {
        "hardware_fingerprint": "machine-a",
        "cpu_environment_fingerprint": "cpu-a",
        "software_fingerprint": "software-a",
        "planning_policy_version": PLANNING_POLICY_VERSION,
        "workload_schema_version": 1,
    }
    for identifier, descriptor in bitnet_workloads(model, 4):
        manager.store_plan(
            f"ie021:v{PLANNING_POLICY_VERSION}:{model.architecture}:{identifier}",
            architecture=model.architecture,
            shape_class=descriptor,
            candidate={
                "status": "selected",
                "configuration": {
                    "backend": "packed-avx2-threaded",
                    "native_threads": 1,
                    "torch_threads": 1,
                    "torch_interop_threads": 1,
                },
            },
            dependencies=dependencies,
        )
    result = resolve_plans(manager, profile, model, 4)
    assert result["status"] == "insufficient"
