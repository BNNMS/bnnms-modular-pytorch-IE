"""Deterministic CPU-only coverage of total profiling deadlines and recovery."""

import subprocess
from types import SimpleNamespace

import pytest

from bananamilkshakes.runtime import hardware_profile as hp


def hardware():
    return {
        "hardware_fingerprint": "cpu",
        "environment_fingerprint": "env",
        "cpu_environment_fingerprint": "cpu-env",
        "accelerator_fingerprint": "gpu",
        "accelerator_environment_fingerprint": "gpu-env",
        "accelerators": {"status": "not_probed"},
    }


@pytest.fixture
def harness(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(hp.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(hp.time, "time", lambda: 1000 + clock.now)
    manager = hp.HardwareProfileManager(
        tmp_path, discovery=lambda **_: hardware(), software={"fingerprint": "sw"}
    )
    calls = []

    def run(command, **kwargs):
        calls.append(kwargs["timeout"])
        return SimpleNamespace(returncode=0, stdout='{"sample": 1}', stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return manager, clock, calls


def job(key="case", **kwargs):
    return {"key": key, "command": lambda _: ["mock-worker"], **kwargs}


@pytest.mark.parametrize("phase", ["discovery", "software", "read", "write"])
def test_initialization_cost_consumes_total_budget(harness, monkeypatch, phase):
    manager, clock, calls = harness

    def spend(function):
        def wrapped(*args, **kwargs):
            clock.now += 3
            return function(*args, **kwargs)

        return wrapped

    if phase == "software":
        manager.software = None
        monkeypatch.setattr(
            hp, "software_compatibility", spend(lambda: {"fingerprint": "sw"})
        )
    elif phase == "discovery":
        manager.discovery = spend(manager.discovery)
    else:
        monkeypatch.setattr(manager.store, phase, spend(getattr(manager.store, phase)))
    result = manager.initialize(profile_jobs=[job()], budget_seconds=2)
    assert result["jobs"] == {"case": "not_run_budget_exhausted"}
    assert result["profiling_budget_exhausted"]
    assert calls == []


def test_worker_timeout_subtracts_all_prelaunch_costs(harness, monkeypatch):
    manager, clock, calls = harness
    original = manager.store.update

    def update(*args):
        clock.now += 0.1
        return original(*args)

    monkeypatch.setattr(manager.store, "update", update)

    def command(_):
        clock.now += 0.1
        return ["mock-worker"]

    manager.initialize(profile_jobs=[job(command=command)], budget_seconds=1)
    # Two initial updates, running-record persistence, then command construction.
    assert calls == [pytest.approx(0.6)]


@pytest.mark.parametrize("phase", ["running_record", "command", "completed_record"])
def test_no_launch_after_persistence_or_command_exhausts_budget(
    harness, monkeypatch, phase
):
    manager, clock, calls = harness
    original = manager.store.update

    def update(kind, transform):
        def wrapped(old):
            value = transform(old)
            status = value.get("records", {}).get("first", {}).get("status")
            if (phase == "running_record" and status == "incomplete") or (
                phase == "completed_record" and status == "completed"
            ):
                clock.now += 2
            return value

        return original(kind, wrapped)

    monkeypatch.setattr(manager.store, "update", update)

    def command(_):
        if phase == "command":
            clock.now += 2
        return ["mock-worker"]

    result = manager.initialize(
        profile_jobs=[job("first", command=command), job("second")], budget_seconds=1
    )
    assert len(calls) == (1 if phase == "completed_record" else 0)
    assert result["jobs"]["second"] == "not_run_budget_exhausted"


@pytest.mark.parametrize("status", ["failed", "timed_out", "unsupported"])
def test_opt_in_recovery_cooldown_cap_and_warm_no_workers(harness, status):
    manager, clock, calls = harness
    manager.initialize(budget_seconds=0)
    manager.store.update(
        "kernels",
        lambda _: {
            "records": {
                "case": {
                    "status": status,
                    "attempt_count": 1,
                    "recorded_at_epoch": 1000,
                    "dependencies": {
                        "hardware_fingerprint": "cpu",
                        "software_fingerprint": "sw",
                    },
                }
            }
        },
    )
    candidate = job(**{f"retry_{status}_after_seconds": 60})
    assert (
        manager.initialize(profile_jobs=[candidate])["jobs"]["case"]
        == f"cached_{status}"
    )
    clock.now = 61
    result = manager.initialize(profile_jobs=[candidate])
    assert result["jobs"]["case"] == (
        "cached_unsupported" if status == "unsupported" else "completed"
    )
    assert len(calls) == (0 if status == "unsupported" else 1)
    manager.initialize(profile_jobs=[candidate])
    assert len(calls) == (0 if status == "unsupported" else 1)
    manager.store.update(
        "kernels",
        lambda old: {
            "records": {
                "case": old["records"]["case"] | {"status": status, "attempt_count": 2}
            }
        },
    )
    clock.now = 1000
    assert (
        manager.initialize(profile_jobs=[candidate])["jobs"]["case"]
        == f"cached_{status}"
    )


def test_transient_failure_is_not_permanently_unsupported():
    assert hp._failure_status("resource temporarily unavailable") == "failed"
    assert hp._failure_status("Backend requires AVX512") == "unsupported"


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), -1])
def test_invalid_budget_rejected(harness, budget):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        harness[0].initialize(budget_seconds=budget)


def test_job_factory_cost_counts_toward_deadline(harness):
    manager, clock, calls = harness

    def factory(_):
        clock.now += 2
        return [job()]

    result = manager.initialize(profile_jobs=factory, budget_seconds=1)
    assert result["jobs"]["case"] == "not_run_budget_exhausted"
    assert calls == []


@pytest.mark.parametrize("expire_during_running_write", [False, True])
def test_many_expired_candidates_use_one_final_merge(
    harness, monkeypatch, expire_during_running_write
):
    manager, clock, calls = harness
    manager.initialize(budget_seconds=0)
    original = manager.store.update
    writes = []

    def update(kind, transform):
        writes.append(kind)
        if expire_during_running_write and len(writes) == 1:
            clock.now += 2
        if len(writes) == (2 if expire_during_running_write else 1):
            # Simulate another process committing a record before our locked merge.
            original(
                "kernels",
                lambda old: {
                    "records": old.get("records", {})
                    | {"concurrent": {"status": "completed"}}
                },
            )
        clock.now += 0.25
        return original(kind, transform)

    monkeypatch.setattr(manager.store, "update", update)
    result = manager.initialize(
        profile_jobs=[job(f"case-{index}") for index in range(100)],
        budget_seconds=1 if expire_during_running_write else 0,
    )
    assert calls == []
    assert writes == ["kernels"] * (2 if expire_during_running_write else 1)
    assert result["measurement_counts"]["not_run"] == 100
    assert result["persistence_seconds"] == pytest.approx(
        2.5 if expire_during_running_write else 0.25
    )
    records, _ = manager.store.read("kernels")
    assert len(records["records"]) == 101
    assert records["records"]["concurrent"]["status"] == "completed"


def test_failed_recovery_requires_explicit_opt_in(harness, monkeypatch):
    manager, clock, calls = harness

    def fail(command, **kwargs):
        calls.append(kwargs["timeout"])
        return SimpleNamespace(returncode=1, stdout="", stderr="temporary failure")

    monkeypatch.setattr(subprocess, "run", fail)
    assert manager.initialize(profile_jobs=[job()])["jobs"]["case"] == "failed"
    clock.now = 100
    assert manager.initialize(profile_jobs=[job()])["jobs"]["case"] == "cached_failed"
    candidate = job(retry_failed_after_seconds=60)
    assert manager.initialize(profile_jobs=[candidate])["jobs"]["case"] == "failed"
    clock.now = 1000
    assert (
        manager.initialize(profile_jobs=[candidate])["jobs"]["case"] == "cached_failed"
    )
    assert len(calls) == 2


def test_retry_uses_residual_total_budget(harness, monkeypatch):
    manager, clock, calls = harness
    manager.initialize(profile_jobs=[job()])
    manager.store.update(
        "kernels",
        lambda old: {
            "records": {
                "case": old["records"]["case"]
                | {"status": "failed", "attempt_count": 1, "recorded_at_epoch": 0}
            }
        },
    )
    original = manager.discovery

    def discover(**kwargs):
        clock.now += 0.5
        return original(**kwargs)

    monkeypatch.setattr(manager, "discovery", discover)
    calls.clear()
    manager.initialize(
        profile_jobs=[job(retry_failed_after_seconds=60)], budget_seconds=1
    )
    assert calls == [pytest.approx(0.5)]
