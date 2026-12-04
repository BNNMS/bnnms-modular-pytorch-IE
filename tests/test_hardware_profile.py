import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from bananamilkshakes.runtime import hardware_profile as hp


def _hardware(cpu="cpu-a", cpu_env="affinity-a", accelerator_env="gpu-a"):
    environment = {"cpu": cpu_env, "accelerator": accelerator_env}
    return {
        "hardware_fingerprint": cpu,
        "accelerator_fingerprint": "gpu-model-a",
        "environment_fingerprint": hp._fingerprint(environment),
        "cpu_environment_fingerprint": hp._fingerprint(cpu_env),
        "accelerator_environment_fingerprint": hp._fingerprint(accelerator_env),
        "cpu": {"runtime_isa": ["avx2"]},
        "memory": {"physical_bytes": 1234, "limits": None},
        "accelerators": {"status": "not_probed"},
    }


def _software(value="software-a"):
    return {"fingerprint": value}


def _job(key, marker, dependencies=None, *, delay=0):
    code = (
        "import json,pathlib,time; "
        f"time.sleep({delay}); "
        f"pathlib.Path({str(marker)!r}).open('a').write('x'); "
        "print(json.dumps({'median_seconds':0.001,'sample_count':1}))"
    )
    return {
        "key": key,
        "dependencies": dependencies or {},
        "command": lambda budget: [sys.executable, "-c", code],
    }


def test_profile_first_warm_and_forced_reprofile(tmp_path):
    calls = tmp_path / "calls"
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    job = _job("scalar", calls)
    first = manager.initialize(profile_jobs=[job], budget_seconds=1)
    assert first["jobs"]["scalar"] == "completed"
    assert first["measurement_counts"]["newly_completed"] == 1
    assert first["reused_measurement_count"] == 0
    assert calls.read_text() == "x"
    second = manager.initialize(profile_jobs=[_job("scalar", calls)], budget_seconds=1)
    assert second["status"] == "hit"
    assert second["jobs"]["scalar"] == "reused"
    assert second["measurement_counts"]["reused_completed"] == 1
    assert second["measurement_counts"]["newly_completed"] == 0
    assert calls.read_text() == "x"
    forced = manager.initialize(
        profile_jobs=[_job("scalar", calls)], budget_seconds=1, force=True
    )
    assert forced["status"] == "reprofile"
    assert calls.read_text() == "xx"
    assert forced["effective_configuration"]["backend_selection_changed"] is False


def test_opt_in_timeout_retry_occurs_once_after_cooldown(tmp_path, monkeypatch):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    marker = tmp_path / "retry"
    job = _job("retry", marker) | {"retry_timed_out_after_seconds": 60}
    original_run = subprocess.run

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    first = manager.initialize(profile_jobs=[job], budget_seconds=1)
    monkeypatch.setattr(subprocess, "run", original_run)
    assert first["jobs"]["retry"] == "timed_out"
    record, _ = manager.store.read("kernels")
    recorded = record["records"]["retry"]["recorded_at_epoch"]
    warm = manager.initialize(profile_jobs=[job], budget_seconds=1)
    assert warm["jobs"]["retry"] == "cached_timed_out"
    monkeypatch.setattr(hp.time, "time", lambda: recorded + 61)
    retried = manager.initialize(profile_jobs=[job], budget_seconds=1)
    assert retried["jobs"]["retry"] == "completed"
    assert marker.read_text() == "x"


def test_selective_cpu_affinity_and_kernel_invalidation(tmp_path):
    state = {"cpu_env": "affinity-a", "cpu_kernel": "kernel-a"}
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles",
        discovery=lambda **_: _hardware(cpu_env=state["cpu_env"]),
        software=_software(),
    )
    scalar_marker, threaded_marker = tmp_path / "scalar", tmp_path / "threaded"

    def jobs():
        return [
            _job("scalar", scalar_marker, {"kernel_fingerprint": state["cpu_kernel"]}),
            _job(
                "threaded",
                threaded_marker,
                {
                    "kernel_fingerprint": "thread-kernel-a",
                    "cpu_environment_fingerprint": hp._fingerprint(state["cpu_env"]),
                },
            ),
        ]

    manager.initialize(profile_jobs=jobs(), budget_seconds=1)
    state["cpu_env"] = "affinity-b"
    result = manager.initialize(profile_jobs=jobs(), budget_seconds=1)
    assert result["jobs"] == {"scalar": "reused", "threaded": "completed"}
    assert result["measurement_counts"]["reused_completed"] == 1
    assert result["measurement_counts"]["newly_completed"] == 1
    assert result["measurement_counts"]["invalidated"] == 1
    assert scalar_marker.read_text() == "x"
    assert threaded_marker.read_text() == "xx"
    state["cpu_kernel"] = "kernel-b"
    result = manager.initialize(profile_jobs=jobs(), budget_seconds=1)
    assert result["jobs"]["scalar"] == "completed"
    assert threaded_marker.read_text() == "xx"


def test_cpu_model_change_invalidates_cpu_kernel_measurement(tmp_path):
    state = {"cpu": "cpu-a"}
    marker = tmp_path / "cpu-measurement"
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles",
        discovery=lambda **_: _hardware(cpu=state["cpu"]),
        software=_software(),
    )
    manager.initialize(profile_jobs=[_job("scalar", marker)], budget_seconds=1)
    state["cpu"] = "cpu-b"
    result = manager.initialize(profile_jobs=[_job("scalar", marker)], budget_seconds=1)
    assert result["jobs"]["scalar"] == "completed"
    assert marker.read_text() == "xx"


def test_gpu_driver_change_does_not_discard_cpu_kernel_measurements(tmp_path):
    state = {"gpu_driver": "driver-a"}
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles",
        discovery=lambda **_: _hardware(accelerator_env=state["gpu_driver"]),
        software=_software(),
    )
    marker = tmp_path / "cpu"
    manager.initialize(profile_jobs=[_job("cpu", marker)], budget_seconds=1)
    state["gpu_driver"] = "driver-b"
    result = manager.initialize(profile_jobs=[_job("cpu", marker)], budget_seconds=1)
    assert result["jobs"]["cpu"] == "reused"
    assert marker.read_text() == "x"


def test_gpu_driver_change_invalidates_only_dependent_plan(tmp_path):
    state = {"driver": "driver-a"}
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles",
        discovery=lambda **_: _hardware(accelerator_env=state["driver"]),
        software=_software(),
    )
    manager.initialize(budget_seconds=0)
    old = _hardware(accelerator_env=state["driver"])
    manager.store_plan(
        "cpu",
        architecture="fixture",
        shape_class={"width": 8},
        candidate={"backend": "packed-scalar"},
        dependencies={
            "cpu_environment_fingerprint": old["cpu_environment_fingerprint"]
        },
    )
    manager.store_plan(
        "gpu",
        architecture="fixture",
        shape_class={"width": 8},
        candidate={"backend": "reference"},
        dependencies={
            "accelerator_environment_fingerprint": old[
                "accelerator_environment_fingerprint"
            ]
        },
    )
    state["driver"] = "driver-b"
    result = manager.initialize(budget_seconds=0)
    assert set(result["invalidated_plans"]) == {"gpu"}


def test_profile_store_recovers_corrupt_schema_and_preserves_atomic_file(
    tmp_path, monkeypatch
):
    store = hp.ProfileStore(tmp_path)
    store.write("hardware", {"hardware_fingerprint": "abc"})
    path = tmp_path / "hardware.json"
    path.write_text("{truncated", encoding="utf-8")
    assert store.read("hardware") == (None, "corrupt")
    path.write_text(json.dumps({"schema_version": 999, "record_type": "hardware"}))
    assert store.read("hardware") == (None, "unsupported_schema")
    store.write("hardware", {"hardware_fingerprint": "abc"})
    original = path.read_bytes()
    monkeypatch.setattr(
        hp.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("interrupted"))
    )
    with pytest.raises(OSError, match="interrupted"):
        store.write("hardware", {"hardware_fingerprint": "new"})
    assert path.read_bytes() == original


def test_profile_store_rejects_malformed_record_shapes(tmp_path):
    store = hp.ProfileStore(tmp_path)
    store.write("kernels", {"records": {"bad": {"dependencies": []}}})
    assert store.read("kernels") == (None, "corrupt")
    store.write("plans", {"plans": ["not a mapping"]})
    assert store.read("plans") == (None, "corrupt")


def test_show_reports_per_record_software_compatibility(tmp_path):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    manager.store.write(
        "kernels",
        {
            "records": {
                "same": {"dependencies": {"software_fingerprint": "software-a"}},
                "changed": {"dependencies": {"software_fingerprint": "software-b"}},
            }
        },
    )
    result = manager.show()
    assert result["software_compatibility"] == {"same": True, "changed": False}


def test_concurrent_updates_do_not_lose_kernel_records(tmp_path):
    store = hp.ProfileStore(tmp_path)

    def write(index):
        store.update(
            "kernels",
            lambda old: {
                "records": old.get("records", {})
                | {str(index): {"status": "completed"}}
            },
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(16)))
    records, status = store.read("kernels")
    assert status == "valid"
    assert len(records["records"]) == 16


def test_profile_timeout_and_budget_exhaustion_are_persisted(tmp_path, monkeypatch):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    slow = {
        "key": "slow",
        "command": lambda budget: [sys.executable, "-c", "import time; time.sleep(2)"],
    }
    result = manager.initialize(profile_jobs=[slow], budget_seconds=1)
    assert result["jobs"]["slow"] == "timed_out"
    assert result["measurement_counts"]["timed_out"] == 1
    assert result["measurement_counts"]["reused_completed"] == 0
    store, _ = manager.store.read("kernels")
    assert store["records"]["slow"]["status"] == "timed_out"
    cached = manager.initialize(profile_jobs=[slow], budget_seconds=1)
    assert cached["jobs"]["slow"] == "cached_timed_out"
    assert cached["measurement_counts"]["cached_timed_out"] == 1
    assert cached["measurement_counts"]["timed_out"] == 0

    fresh = hp.HardwareProfileManager(
        tmp_path / "other", discovery=lambda **_: _hardware(), software=_software()
    )
    result = fresh.initialize(profile_jobs=[slow], budget_seconds=0)
    assert result["profiling_budget_exhausted"]
    records, _ = fresh.store.read("kernels")
    assert records["records"]["slow"]["status"] == "not_run_budget_exhausted"


def test_resume_continues_not_run_jobs_without_repeating_completed_jobs(tmp_path):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    completed_marker = tmp_path / "completed"
    resumed_marker = tmp_path / "resumed"
    completed = _job("completed", completed_marker)
    deferred = _job("deferred", resumed_marker)
    manager.initialize(profile_jobs=[completed], budget_seconds=1)
    assert completed_marker.read_text() == "x"

    partial = manager.initialize(profile_jobs=[completed, deferred], budget_seconds=0)
    assert partial["jobs"] == {
        "completed": "reused",
        "deferred": "not_run_budget_exhausted",
    }
    assert completed_marker.read_text() == "x"
    assert not resumed_marker.exists()

    warm = manager.initialize(profile_jobs=[completed, deferred], budget_seconds=1)
    assert warm["jobs"]["deferred"] == "cached_not_run_budget_exhausted"
    assert not resumed_marker.exists()

    continuation = manager.initialize(
        profile_jobs=[completed, deferred | {"retry_when_budget_available": True}],
        budget_seconds=1,
    )
    assert continuation["jobs"] == {"completed": "reused", "deferred": "completed"}
    assert completed_marker.read_text() == "x"
    assert resumed_marker.read_text() == "x"
    records, _ = manager.store.read("kernels")
    assert records["records"]["completed"]["status"] == "completed"
    assert records["records"]["deferred"]["status"] == "completed"


def test_unsupported_profile_candidate_has_explicit_status(tmp_path, monkeypatch):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr="Backend requires AVX512"
        ),
    )
    result = manager.initialize(
        profile_jobs=[{"key": "avx512", "command": lambda _: ["worker"]}],
        budget_seconds=1,
    )
    assert result["jobs"]["avx512"] == "unsupported"
    assert result["measurement_counts"]["unsupported"] == 1


def test_partial_profile_results_are_saved_after_each_job(tmp_path, monkeypatch):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    calls = iter(
        [
            SimpleNamespace(returncode=0, stdout='{"latency":1}', stderr=""),
        ]
    )

    def fake_run(*args, **kwargs):
        try:
            return next(calls)
        except StopIteration:
            raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    jobs = [
        {"key": "done", "command": lambda _: ["first"]},
        {"key": "timeout", "command": lambda _: ["second"]},
    ]
    result = manager.initialize(profile_jobs=jobs, budget_seconds=1)
    assert result["jobs"] == {"done": "completed", "timeout": "timed_out"}
    assert result["measurement_counts"]["newly_completed"] == 1
    assert result["measurement_counts"]["timed_out"] == 1
    assert result["reused_measurement_count"] == 0
    records, _ = manager.store.read("kernels")
    assert records["records"]["done"]["status"] == "completed"
    assert records["records"]["timeout"]["status"] == "timed_out"


def test_unwritable_profile_storage_falls_back_without_blocking(tmp_path, monkeypatch):
    manager = hp.HardwareProfileManager(
        tmp_path / "profiles", discovery=lambda **_: _hardware(), software=_software()
    )
    monkeypatch.setattr(
        manager.store,
        "write",
        lambda *_: (_ for _ in ()).throw(PermissionError("read only")),
    )
    monkeypatch.setattr(
        manager.store,
        "update",
        lambda *_: (_ for _ in ()).throw(PermissionError("read only")),
    )
    result = manager.initialize(budget_seconds=0)
    assert "unavailable" in result["persistence_status"]


def test_discovery_is_deterministic_and_does_not_probe_accelerators_by_default():
    first = hp.discover_hardware()
    second = hp.discover_hardware()
    assert first["hardware_fingerprint"] == second["hardware_fingerprint"]
    assert first["environment_fingerprint"] == second["environment_fingerprint"]
    assert first["accelerators"]["status"] == "not_probed"
    assert first["cpu"]["physical_cores"] is None or first["cpu"]["physical_cores"] > 0
    assert first["cpu"]["caches"] is None or len(first["cpu"]["caches"]) > 0


def test_execution_plan_rejects_activation_and_prompt_payloads(tmp_path):
    manager = hp.HardwareProfileManager(tmp_path)
    with pytest.raises(ValueError, match="cannot contain"):
        manager.store_plan(
            "bad",
            architecture="fixture",
            shape_class={"width": 8},
            candidate={"backend": "packed-scalar", "activations": [1]},
            dependencies={},
        )
