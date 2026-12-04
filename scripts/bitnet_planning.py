"""BitNet's candidate and workload provider for the generic execution planner."""

from __future__ import annotations

import hashlib
import json
import math
import sys

from bananamilkshakes.core.bitnet_planning import (
    bitnet_resource_estimate as resource_estimate,
)
from bananamilkshakes.core.bitnet_planning import (
    bitnet_workloads,
    candidate_configurations,
    eligible_configurations,
)
from bananamilkshakes.runtime.execution_planner import (
    DEFAULT_GENERATION_TOKENS,
    MIN_IMPROVEMENT,
    PLANNING_POLICY_VERSION,
    SESSION_DECISION_SCHEMA_VERSION,
    latency_estimate,
)


def profile_jobs(root, hardware, model, prompt_rows, *, resume=False):
    workloads = bitnet_workloads(model, prompt_rows)
    candidates = [
        value
        for value in eligible_configurations(hardware.get("cpu", {}))
        if value["eligible_for_evaluation"]
    ]
    resources = hardware.get("cpu", {}) | {
        "memory_limits": hardware.get("memory", {}).get("limits")
    }
    resident_bytes = _resident_bytes(model)
    backend_source = root / "native/bitnet_packed_scalar.cpp"
    reference_source = root / "src/bananamilkshakes/core/bitnet.py"
    avx2_source = root / "native/bitnet_packed_avx2_tiled.cpp"
    thread_header = root / "native/bitnet_thread_pool.hpp"
    jobs = []
    for identifier, descriptor in workloads:
        for candidate in candidates:
            estimate = resource_estimate(
                descriptor, candidate, resources, resident_model_bytes=resident_bytes
            )
            if estimate["fits_reported_process_limit"] is False:
                continue
            backend = candidate["backend"]
            sources = [backend_source]
            build_flavor = "scalar"
            if backend.endswith("avx2-threaded"):
                sources = [backend_source, avx2_source, thread_header]
                build_flavor = "avx2_tiled"
            elif backend == "reference":
                sources = [reference_source]
            digest = hashlib.sha256()
            for source in sources:
                digest.update(source.name.encode())
                digest.update(source.read_bytes())
            build_cache_present = (
                bool(
                    list(
                        (root / ".cache/native-bitnet").glob(
                            f"*/bitnet_{build_flavor}.*"
                        )
                    )
                )
                if backend != "reference"
                else None
            )
            key = (
                f"ie021:{identifier}:{backend}:n{candidate['native_threads']}"
                f":t{candidate['torch_threads']}:i{candidate['torch_interop_threads']}"
                ":layout1:v1"
            )
            jobs.append(
                {
                    "key": key,
                    "retry_timed_out_after_seconds": 3600,
                    "dependencies": {
                        "workload_id": identifier,
                        "workload_schema_version": descriptor["schema_version"],
                        "kernel_fingerprint": digest.hexdigest(),
                        "native_build_cache_present": build_cache_present,
                        "cpu_environment_fingerprint": hardware[
                            "cpu_environment_fingerprint"
                        ],
                    },
                    "command": lambda budget, backend=backend, candidate=candidate, descriptor=descriptor: [
                        sys.executable,
                        str(root / "scripts/hardware_profile_worker.py"),
                        "--backend",
                        backend,
                        "--threads",
                        str(candidate["native_threads"]),
                        "--torch-threads",
                        str(candidate["torch_threads"]),
                        "--torch-interop-threads",
                        str(candidate["torch_interop_threads"]),
                        "--rows",
                        str(descriptor["input_rows"]),
                        "--input-width",
                        str(descriptor["input_width"]),
                        "--output-width",
                        str(descriptor["output_width"]),
                        "--budget",
                        str(budget),
                    ],
                }
            )
    # Complete the baseline shape set, then the median supported native worker
    # configuration, before spreading the budget across less informative cases.
    configs = list(
        dict.fromkeys(
            (
                job["key"].split(":")[2],
                int(job["key"].split(":")[3][1:]),
                int(job["key"].split(":")[4][1:]),
            )
            for job in jobs
        )
    )
    references = sorted(
        (config for config in configs if config[0] == "reference"),
        key=lambda config: (config[2], config[1]),
    )
    avx = sorted(
        (config for config in configs if config[0] == "packed-avx2-threaded"),
        key=lambda config: (config[1], config[2]),
    )
    scalars = sorted(
        (config for config in configs if config[0] == "packed-scalar"),
        key=lambda config: (config[2], config[1]),
    )
    ordered_configs = []
    if references:
        ordered_configs.append(references[0])
        ordered_configs.extend(references[1:])
    if avx:
        # Prefer the median of the provider's legal worker counts, not the
        # maximum or a host/model-specific fixed count.
        central_worker = sorted({config[1] for config in avx})[
            len({config[1] for config in avx}) // 2
        ]
        primary = min(
            (
                config
                for config in avx
                if config[1] == central_worker and config[2] == 1
            ),
            default=avx[0],
        )
        ordered_configs.append(primary)
        ordered_configs.extend(config for config in avx if config != primary)
    ordered_configs.extend(scalars)
    config_rank = {config: index for index, config in enumerate(ordered_configs)}
    workload_rank = {
        identifier: index for index, (identifier, _) in enumerate(workloads)
    }
    for job in jobs:
        parts = job["key"].split(":")
        config = (parts[2], int(parts[3][1:]), int(parts[4][1:]))
        job["retry_when_budget_available"] = bool(resume)
        job["_progressive_rank"] = (config_rank[config], workload_rank[parts[1]])
    jobs.sort(key=lambda job: job["_progressive_rank"])
    for job in jobs:
        job.pop("_progressive_rank", None)
    return jobs


def _plan_dependencies(profile_result):
    hardware = profile_result.get("hardware", {})
    return {
        "hardware_fingerprint": hardware.get("hardware_fingerprint"),
        "cpu_environment_fingerprint": hardware.get("cpu_environment_fingerprint"),
        "software_fingerprint": profile_result.get("software_fingerprint"),
        "planning_policy_version": PLANNING_POLICY_VERSION,
        "workload_schema_version": 1,
    }


def resolve_plans(
    manager,
    profile_result,
    model,
    prompt_rows,
    *,
    generation_tokens=DEFAULT_GENERATION_TOKENS,
    constraints=None,
):
    """Score one safe session configuration from exact-shape phase evidence."""
    if type(prompt_rows) is not int or prompt_rows < 1:
        raise ValueError("prompt_rows must be a positive integer")
    if type(generation_tokens) is not int or generation_tokens < 0:
        raise ValueError("generation_tokens must be a nonnegative integer")
    constraints = constraints or {}
    workloads = bitnet_workloads(model, prompt_rows)
    dependencies = _plan_dependencies(profile_result)
    assumptions = {
        "objective_version": 1,
        "decision_schema_version": SESSION_DECISION_SCHEMA_VERSION,
        "prompt_rows": prompt_rows,
        "prefill_measurement_rows": max(
            descriptor["input_rows"]
            for _, descriptor in workloads
            if descriptor["phase"] == "prefill"
        ),
        "expected_generation_tokens": generation_tokens,
        # Prefill logits supply token one. Later tokens are produced by decode.
        "token_producing_decode_steps": max(generation_tokens - 1, 0),
        "prefill_row_cost_policy": "use_exact_measured_ceiling-class_cost_without_downscaling",
    }
    objective_identity = {
        "architecture": model.architecture,
        **assumptions,
        "workloads": [descriptor for _, descriptor in workloads],
    }
    identity_hash = hashlib.sha256(
        json.dumps(objective_identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    plan_id = f"ie021b:v{PLANNING_POLICY_VERSION}:{model.architecture}:{identity_hash}"
    stored, _ = manager.read_execution_plans()
    kernels, _ = manager.store.read("kernels")
    records = kernels.get("records", {}) if kernels else {}
    hardware = profile_result.get("hardware", {})
    cpu = hardware.get("cpu", {}) | {
        "memory_limits": hardware.get("memory", {}).get("limits")
    }
    configurations = [
        config
        for config in candidate_configurations(hardware.get("cpu", {}))
        if _matches(config, constraints)
    ]
    resident_bytes = _resident_bytes(model)
    measurement_state_fingerprint = _measurement_state_fingerprint(
        workloads, configurations, records
    )

    prior = stored.get(plan_id)
    prior_candidate = prior.get("candidate", {}) if isinstance(prior, dict) else {}
    prior_decision = prior_candidate.get("decision", {})
    if (
        isinstance(prior, dict)
        and prior.get("dependencies") == dependencies
        and prior.get("shape_class") == objective_identity
        and prior_candidate.get("decision_schema_version")
        == SESSION_DECISION_SCHEMA_VERSION
        and _session_decision_valid(
            prior_decision,
            workloads,
            records,
            dependencies,
            configurations,
            cpu,
            resident_bytes,
            measurement_state_fingerprint,
        )
    ):
        result = dict(prior_decision)
        result["compatible_plans_reused"] = 1
        result["workload_count"] = len(workloads)
        result["coverage"] = _measurement_coverage(workloads, configurations, records)
        return result

    phase_scores = {phase: {} for phase in ("prefill", "decode")}
    phase_evaluations = {phase: [] for phase in ("prefill", "decode")}
    expected_by_phase = _by_phase(workloads)
    for config in configurations:
        config_key = _config_id(config)
        for phase in ("prefill", "decode"):
            required = expected_by_phase.get(phase, [])
            items, reason = _measure_configuration(
                config,
                required,
                records,
                dependencies,
                cpu,
                resident_bytes,
            )
            evaluation = {
                "configuration": config,
                "matched_workloads": len(items),
                "required_workloads": len(required),
                "status": "measured" if reason is None else reason,
            }
            if reason is None:
                upper = sum(
                    item["upper_seconds"] * item["descriptor"]["projection_count"]
                    for item in items
                )
                lower = sum(
                    item["lower_seconds"] * item["descriptor"]["projection_count"]
                    for item in items
                )
                setup = max(item["setup_seconds"] for item in items)
                score = {
                    "configuration": config,
                    "upper_seconds": upper,
                    "lower_seconds": lower,
                    "setup_seconds": setup,
                    "diagnostic_phase_cost_seconds": upper + setup,
                    "items": items,
                }
                phase_scores[phase][config_key] = score
                evaluation.update(
                    estimated_projection_seconds=upper,
                    lower_projection_seconds=lower,
                    setup_proxy_seconds=setup,
                )
            phase_evaluations[phase].append(evaluation)

    # Independent phase winners remain visible for diagnosis, but are not
    # independently applied by the current session-wide BitNet runtime.
    phase_recommendations = {}
    for phase in ("prefill", "decode"):
        scores = list(phase_scores[phase].values())
        baseline_scores = [
            score
            for score in scores
            if score["configuration"]["backend"] == "reference"
        ]
        baseline = min(
            baseline_scores,
            key=lambda score: (
                score["diagnostic_phase_cost_seconds"],
                _config_id(score["configuration"]),
            ),
            default=None,
        )
        alternatives = sorted(
            (
                score
                for score in scores
                if score["configuration"]["backend"] != "reference"
            ),
            key=lambda score: (
                score["diagnostic_phase_cost_seconds"],
                _config_id(score["configuration"]),
            ),
        )
        independent = alternatives[0] if alternatives else None
        if (
            independent
            and baseline
            and independent["diagnostic_phase_cost_seconds"]
            <= (baseline["lower_seconds"] + baseline["setup_seconds"])
            * (1 - MIN_IMPROVEMENT)
        ):
            phase_recommendations[phase] = independent
        elif baseline:
            phase_recommendations[phase] = baseline

    common_scores = []
    for config in configurations:
        if config["backend"] == "reference":
            continue
        prefill = phase_scores["prefill"].get(_config_id(config))
        decode = phase_scores["decode"].get(_config_id(config))
        if prefill is None or decode is None:
            continue
        all_items = prefill["items"] + decode["items"]
        setup_once = max(item["setup_seconds"] for item in all_items)
        decode_steps = assumptions["token_producing_decode_steps"]
        common_scores.append(
            {
                "configuration": config,
                "setup_once_seconds": setup_once,
                "prefill_projection_seconds": prefill["upper_seconds"],
                "decode_step_projection_seconds": decode["upper_seconds"],
                "lower_prefill_projection_seconds": prefill["lower_seconds"],
                "lower_decode_step_projection_seconds": decode["lower_seconds"],
                "estimated_session_projection_seconds": setup_once
                + prefill["upper_seconds"]
                + decode_steps * decode["upper_seconds"],
                "items": all_items,
            }
        )
    common_scores.sort(
        key=lambda score: (
            score["estimated_session_projection_seconds"],
            _config_id(score["configuration"]),
        )
    )
    reference_scores = []
    for config in configurations:
        if config["backend"] != "reference":
            continue
        prefill = phase_scores["prefill"].get(_config_id(config))
        decode = phase_scores["decode"].get(_config_id(config))
        if prefill is None or decode is None:
            continue
        setup_once = max(
            item["setup_seconds"] for item in prefill["items"] + decode["items"]
        )
        steps = assumptions["token_producing_decode_steps"]
        reference_scores.append(
            {
                "configuration": config,
                "setup_once_seconds": setup_once,
                "upper_seconds": setup_once
                + prefill["upper_seconds"]
                + steps * decode["upper_seconds"],
                "lower_seconds": setup_once
                + prefill["lower_seconds"]
                + steps * decode["lower_seconds"],
                "items": prefill["items"] + decode["items"],
            }
        )
    baseline = min(
        reference_scores,
        key=lambda score: (
            score["upper_seconds"],
            _config_id(score["configuration"]),
        ),
        default=None,
    )
    winner = common_scores[0] if common_scores else None
    optimized = bool(
        winner
        and baseline
        and winner["estimated_session_projection_seconds"]
        <= baseline["lower_seconds"] * (1 - MIN_IMPROVEMENT)
    )
    coverage = _measurement_coverage(workloads, configurations, records)
    search_complete = all(
        _config_id(config) in phase_scores["prefill"]
        and _config_id(config) in phase_scores["decode"]
        for config in configurations
    )
    if optimized:
        status = "optimized"
        decision_reason = "meaningful_improvement"
        decision_reasons = [decision_reason]
        rationale = "lowest eligible measured common configuration clears the conservative session margin"
    elif search_complete and baseline:
        status = "baseline_retained"
        decision_reason = "no_meaningful_improvement"
        decision_reasons = [decision_reason]
        rationale = "no_meaningful_improvement_over_eligible_reference_baseline"
    else:
        status = "insufficient"
        observed_rejections = {
            item["status"]
            for values in phase_evaluations.values()
            for item in values
            if item["status"] != "measured"
        }
        decision_reasons = sorted(observed_rejections)
        if coverage["completed"] < coverage["required"]:
            decision_reason = "insufficient_measurements"
        else:
            decision_reason = next(
                (
                    reason
                    for reason in (
                        "excessive_variability_or_invalid_samples",
                        "missing_setup_metadata",
                        "numerically_unqualified",
                        "incompatible_measurements",
                        "resource_constraint",
                        "insufficient_samples",
                    )
                    if reason in observed_rejections
                ),
                "insufficient_measurements",
            )
        rationale = decision_reason
    selected = winner["configuration"] if optimized else None
    baseline_record = None
    if baseline:
        baseline_record = {
            "configuration": baseline["configuration"],
            "estimated_session_upper_seconds": baseline["upper_seconds"],
            "estimated_session_lower_seconds": baseline["lower_seconds"],
        }
    phase_records = {
        phase: {
            "configuration": score["configuration"],
            "estimated_projection_seconds": score["upper_seconds"],
            "setup_proxy_seconds": score["setup_seconds"],
        }
        for phase, score in phase_recommendations.items()
    }
    evidence_items = []
    evidence_configs = []
    if winner and optimized:
        evidence_configs.append(winner["configuration"])
    if baseline:
        evidence_configs.append(baseline["configuration"])
    evidence_configs.extend(
        record["configuration"] for record in phase_records.values()
    )
    seen_refs = set()
    for config in evidence_configs:
        for phase in ("prefill", "decode"):
            score = phase_scores[phase].get(_config_id(config))
            if score:
                evidence_items.extend(score["items"])
    evidence = {}
    for item in evidence_items:
        reference = item["reference"]
        if reference not in seen_refs:
            seen_refs.add(reference)
            evidence[reference] = _measurement_digest(records[reference])
    decision = {
        "status": status,
        "configuration": selected,
        "rationale": rationale,
        "decision_reason": decision_reason,
        "decision_reasons": decision_reasons,
        "baseline": baseline_record,
        "phase_recommendations": phase_records,
        "session_estimate": {
            "objective": "one_time_setup + prefill_projection_cost + (generation_tokens - 1) * decode_projection_cost",
            "estimated_projection_seconds": winner[
                "estimated_session_projection_seconds"
            ]
            if optimized
            else None,
            "baseline_lower_projection_seconds": baseline["lower_seconds"]
            if baseline
            else None,
            "minimum_improvement_fraction": MIN_IMPROVEMENT,
            "one_time_setup_seconds": winner["setup_once_seconds"]
            if optimized
            else None,
            "prefill_projection_seconds": winner["prefill_projection_seconds"]
            if optimized
            else None,
            "decode_step_projection_seconds": winner["decode_step_projection_seconds"]
            if optimized
            else None,
            "measurement_kind": "synthetic_projection_estimate_not_end_to_end_model_latency",
            "search_complete": search_complete,
        },
        "assumptions": assumptions,
        "evidence": evidence,
        "measurement_state_fingerprint": measurement_state_fingerprint,
        "workload_descriptors": [descriptor for _, descriptor in workloads],
        "coverage": coverage,
        "candidate_evaluations": phase_evaluations,
        "compatible_plans_reused": 0,
        "workload_count": len(workloads),
        "candidate_eligibility": _candidate_eligibility(
            hardware.get("cpu", {}), phase_evaluations, selected
        ),
        "plan_storage_status": "available",
    }
    if not constraints:
        try:
            manager.store_plan(
                plan_id,
                architecture=model.architecture,
                shape_class=objective_identity,
                candidate={
                    "decision_schema_version": SESSION_DECISION_SCHEMA_VERSION,
                    "decision": decision,
                },
                dependencies=dependencies,
            )
            # IE-021 stored the same full phase recommendation repeatedly on
            # each projection record. Remove those obsolete decision copies,
            # not the raw kernel measurements they reference.
            manager.store.update(
                "plans",
                lambda old: {
                    "plans": {
                        key: value
                        for key, value in old.get("plans", {}).items()
                        if not (
                            (
                                key.startswith(f"ie021:v2:{model.architecture}:")
                                or _obsolete_session_plan(key, model.architecture)
                            )
                            and key != plan_id
                        )
                    }
                },
            )
        except OSError:
            decision["plan_storage_status"] = "unavailable"
    return decision


def _measure_configuration(config, workloads, records, dependencies, cpu, resident):
    """Return exact, qualified samples or a specific conservative rejection."""
    items = []
    rejected = "insufficient_measurements"
    for identifier, descriptor in workloads:
        resource = resource_estimate(
            descriptor, config, cpu, resident_model_bytes=resident
        )
        if resource["fits_reported_process_limit"] is False:
            return [], "resource_constraint"
        key = (
            f"ie021:{identifier}:{config['backend']}:n{config['native_threads']}"
            f":t{config['torch_threads']}:i{config['torch_interop_threads']}"
            ":layout1:v1"
        )
        record = records.get(key)
        if not isinstance(record, dict) or record.get("status") != "completed":
            continue
        deps = record.get("dependencies") or {}
        measurement = record.get("measurement") or {}
        expected_shape = {
            "tokens": descriptor["input_rows"],
            "input_width": descriptor["input_width"],
            "output_width": descriptor["output_width"],
        }
        if (
            not isinstance(deps.get("kernel_fingerprint"), str)
            or "native_build_cache_present" not in deps
            or deps.get("hardware_fingerprint")
            != dependencies.get("hardware_fingerprint")
            or deps.get("software_fingerprint")
            != dependencies.get("software_fingerprint")
            or deps.get("cpu_environment_fingerprint")
            != dependencies.get("cpu_environment_fingerprint")
            or deps.get("workload_id") != identifier
            or deps.get("workload_schema_version") != descriptor["schema_version"]
            or measurement.get("shape_class") != expected_shape
            or measurement.get("backend") != config["backend"]
        ):
            rejected = "incompatible_measurements"
            continue
        expected_check = (
            "reference_self_consistency"
            if config["backend"] == "reference"
            else "exact_integer_accumulators_against_packed_scalar"
        )
        if measurement.get("correctness_check") != expected_check:
            rejected = "numerically_unqualified"
            continue
        samples = measurement.get("warm_samples_seconds")
        if not isinstance(samples, list) or len(samples) < 5:
            rejected = "insufficient_samples"
            continue
        upper = latency_estimate(measurement)
        lower = latency_estimate(measurement, lower=True)
        if upper is None or lower is None:
            rejected = "excessive_variability_or_invalid_samples"
            continue
        setup = measurement.get("setup_seconds")
        if type(setup) not in (int, float) or not math.isfinite(setup) or setup < 0:
            rejected = "missing_setup_metadata"
            continue
        items.append(
            {
                "reference": key,
                "descriptor": descriptor,
                "upper_seconds": upper,
                "lower_seconds": lower,
                "setup_seconds": setup,
                "resource_estimate": resource,
            }
        )
    if len(items) != len(workloads):
        return items, rejected
    return items, None


def _measurement_coverage(workloads, configurations, records):
    expected = 0
    completed = 0
    statuses = {}
    for identifier, _ in workloads:
        for config in configurations:
            expected += 1
            key = (
                f"ie021:{identifier}:{config['backend']}:n{config['native_threads']}"
                f":t{config['torch_threads']}:i{config['torch_interop_threads']}"
                ":layout1:v1"
            )
            status = (records.get(key) or {}).get("status", "missing")
            statuses[status] = statuses.get(status, 0) + 1
            completed += status == "completed"
    return {"completed": completed, "required": expected, "statuses": statuses}


def _session_decision_valid(
    decision,
    workloads,
    records,
    dependencies,
    configurations,
    cpu,
    resident,
    measurement_state_fingerprint,
):
    if not isinstance(decision, dict) or decision.get("status") not in {
        "optimized",
        "baseline_retained",
        "insufficient",
    }:
        return False
    if decision.get("measurement_state_fingerprint") != measurement_state_fingerprint:
        return False
    selected = decision.get("configuration")
    if selected is not None and not any(
        _same_config(selected, config) for config in configurations
    ):
        return False
    evidence = decision.get("evidence")
    if not isinstance(evidence, dict):
        return False
    allowed_config_ids = {_config_id(config) for config in configurations}
    for reference, fingerprint in evidence.items():
        record = records.get(reference)
        parts = reference.split(":")
        if len(parts) < 7:
            return False
        try:
            evidence_config = {
                "backend": parts[2],
                "native_threads": int(parts[3][1:]),
                "torch_threads": int(parts[4][1:]),
                "torch_interop_threads": int(parts[5][1:]),
            }
        except (ValueError, IndexError):
            return False
        if _config_id(evidence_config) not in allowed_config_ids:
            return False
        for _, descriptor in workloads:
            if (
                resource_estimate(
                    descriptor, evidence_config, cpu, resident_model_bytes=resident
                )["fits_reported_process_limit"]
                is False
            ):
                return False
        if (
            not isinstance(record, dict)
            or record.get("status") != "completed"
            or _measurement_digest(record) != fingerprint
            or record.get("dependencies", {}).get("hardware_fingerprint")
            != dependencies.get("hardware_fingerprint")
            or record.get("dependencies", {}).get("software_fingerprint")
            != dependencies.get("software_fingerprint")
            or record.get("dependencies", {}).get("cpu_environment_fingerprint")
            != dependencies.get("cpu_environment_fingerprint")
        ):
            return False
    return bool(evidence)


def _measurement_state_fingerprint(workloads, configurations, records):
    """Fingerprint every expected workload/config slot, including missing work.

    Evidence references alone cannot detect a newly completed record that was
    absent when an insufficient decision was made. The bounded provider matrix
    is small, so include each relevant record state in the decision dependency.
    """
    entries = []
    for identifier, _ in workloads:
        for config in configurations:
            reference = (
                f"ie021:{identifier}:{config['backend']}:n{config['native_threads']}"
                f":t{config['torch_threads']}:i{config['torch_interop_threads']}"
                ":layout1:v1"
            )
            record = records.get(reference)
            entries.append(
                {
                    "reference": reference,
                    "status": record.get("status", "unknown")
                    if isinstance(record, dict)
                    else "missing",
                    "record_digest": _measurement_digest(record)
                    if isinstance(record, dict)
                    else None,
                }
            )
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _obsolete_session_plan(key, architecture):
    prefix = "ie021b:v"
    if not key.startswith(prefix) or f":{architecture}:" not in key:
        return False
    try:
        version = int(key[len(prefix) :].split(":", 1)[0])
    except (ValueError, IndexError):
        return False
    return version < PLANNING_POLICY_VERSION


def _matches(candidate, constraints):
    return all(
        type(candidate.get(key)) is type(value) and candidate.get(key) == value
        for key, value in constraints.items()
    )


def _same_config(left, right):
    return (
        isinstance(left, dict)
        and left.keys() == right.keys()
        and all(
            type(left[key]) is type(right[key]) and left[key] == right[key]
            for key in right
        )
    )


def _measurement_digest(record):
    evidence = {key: record.get(key) for key in ("measurement", "dependencies")}
    return hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _plan_measurements_valid(
    candidate, descriptor, workloads, records, dependencies, *, require_baseline=True
):
    references = candidate.get("measurement_refs")
    configuration = candidate.get("configuration", {})
    fingerprints = candidate.get("measurement_fingerprints")
    if not isinstance(fingerprints, dict):
        return False
    if not isinstance(references, list) or not references:
        return False
    expected_shapes = {
        (
            shape["input_rows"],
            shape["input_width"],
            shape["output_width"],
        )
        for _, shape in workloads
        if shape["phase"] == descriptor["phase"]
    }
    observed_shapes = set()
    suffix = (
        f":{configuration.get('backend')}:n{configuration.get('native_threads')}"
        f":t{configuration.get('torch_threads')}"
        f":i{configuration.get('torch_interop_threads')}:layout1:v1"
    )
    for reference in references:
        if not isinstance(reference, str):
            return False
        record = records.get(reference) or {}
        if not isinstance(record, dict):
            return False
        measurement = record.get("measurement") or {}
        if not isinstance(measurement, dict):
            return False
        shape = measurement.get("shape_class") or {}
        if not isinstance(shape, dict):
            return False
        record_dependencies = record.get("dependencies") or {}
        if not isinstance(record_dependencies, dict):
            return False
        shape_key = (
            shape.get("tokens"),
            shape.get("input_width"),
            shape.get("output_width"),
        )
        setup_seconds = measurement.get("setup_seconds")
        if (
            not reference.endswith(suffix)
            or fingerprints.get(reference) != _measurement_digest(record)
            or record.get("status") != "completed"
            or not expected_shapes
            or not all(type(value) is int and value > 0 for value in shape_key)
            or shape_key not in expected_shapes
            or record_dependencies.get("hardware_fingerprint")
            != dependencies.get("hardware_fingerprint")
            or record_dependencies.get("software_fingerprint")
            != dependencies.get("software_fingerprint")
            or record_dependencies.get("cpu_environment_fingerprint")
            != dependencies.get("cpu_environment_fingerprint")
            or record_dependencies.get("workload_id") != reference.split(":", 2)[1]
            or record_dependencies.get("workload_schema_version") != 1
            or not isinstance(record_dependencies.get("kernel_fingerprint"), str)
            or "native_build_cache_present" not in record_dependencies
            or _conservative_latency(measurement) is None
            or type(setup_seconds) not in (int, float)
            or not math.isfinite(setup_seconds)
            or setup_seconds < 0
        ):
            return False
        observed_shapes.add(shape_key)
    if observed_shapes != expected_shapes:
        return False
    if not require_baseline:
        return True
    baseline = candidate.get("baseline")
    return (
        isinstance(baseline, dict)
        and isinstance(baseline.get("configuration"), dict)
        and baseline["configuration"].get("backend") == "reference"
        and _plan_measurements_valid(
            baseline,
            descriptor,
            workloads,
            records,
            dependencies,
            require_baseline=False,
        )
    )


def _configuration_only(candidate):
    """Strip qualification metadata before comparing a supported configuration."""
    return {
        key: candidate[key]
        for key in (
            "backend",
            "native_threads",
            "torch_threads",
            "torch_interop_threads",
        )
    }


def _candidate_eligibility(cpu, evaluations, selected):
    required_phases = {"prefill", "decode"}
    result = eligible_configurations(cpu)
    for candidate in result:
        measured_phases = {
            phase
            for phase, phase_values in evaluations.items()
            if any(
                _same_config(
                    item.get("configuration", {}), _configuration_only(candidate)
                )
                and item.get("status") == "measured"
                for item in phase_values
            )
        }
        candidate["performance_measured"] = (
            measured_phases == required_phases
            if evaluations
            else _same_config(_configuration_only(candidate), selected or {})
        )
        candidate["eligible_for_selection"] = (
            candidate["eligible_for_evaluation"] and candidate["performance_measured"]
        )
        candidate["selected_for_execution"] = bool(
            selected and _same_config(_configuration_only(candidate), selected)
        )
    return result


def _config_id(candidate):
    return ":".join(
        str(candidate[key])
        for key in (
            "backend",
            "native_threads",
            "torch_threads",
            "torch_interop_threads",
        )
    )


def _conservative_latency(measurement):
    return latency_estimate(measurement)


def _by_phase(workloads):
    phases = {}
    for identifier, descriptor in workloads:
        phases.setdefault(descriptor["phase"], []).append((identifier, descriptor))
    return phases


def _resident_bytes(model):
    tensors = []
    for name in ("parameters", "buffers"):
        method = getattr(model, name, None)
        if method is not None:
            tensors.extend(method())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)
