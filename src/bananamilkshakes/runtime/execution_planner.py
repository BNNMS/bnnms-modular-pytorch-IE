"""Conservative, architecture-independent execution planning primitives."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass

WORKLOAD_SCHEMA_VERSION = 1
PLANNING_POLICY_VERSION = 4
SESSION_DECISION_SCHEMA_VERSION = 2
DEFAULT_GENERATION_TOKENS = 32
MIN_SAMPLES = 5
MIN_IMPROVEMENT = 0.10


@dataclass(frozen=True)
class WorkloadDescriptor:
    """Serializable operator identity shared by architecture-specific providers.

    Representation names are opaque provider-owned labels. No model tensors or
    activation values belong in this descriptor. Providers export plain mappings
    to keep persisted records and existing planner consumers JSON-compatible.
    """

    architecture: str
    operator_family: str
    weight_representation: str
    layout_version: int
    input_width: int
    output_width: int
    activation_representation: str
    accumulation: str
    input_rows: int
    input_row_class: str
    phase: str
    projection_count: int = 1
    schema_version: int = WORKLOAD_SCHEMA_VERSION

    def to_dict(self):
        return asdict(self)


def workload_id(descriptor):
    # Projection multiplicity affects model scoring, not an individual kernel sample.
    value = {
        key: item
        for key, item in descriptor.items()
        if key not in {"architecture", "projection_count"}
    }
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def resource_estimate(descriptor, candidate, cpu, *, resident_model_bytes=0):
    """Estimate payloads and constraints, never infer residency or kernel tiling.

    Providers supply weight, activation, and workspace byte estimates explicitly.
    ``workspace_limit_bytes`` and ``memory_limit_bytes`` are hard constraints.
    Cache instances are not summed: workers are unpinned within process affinity.
    """

    def nonnegative(value):
        return type(value) is int and value >= 0

    def positive(value):
        return nonnegative(value) and value > 0

    if not nonnegative(resident_model_bytes):
        raise ValueError("Resident model bytes must be a nonnegative integer")
    for key in (
        "weight_bytes_estimate",
        "activation_bytes_estimate",
        "workspace_bytes_estimate",
    ):
        if key not in descriptor:
            raise ValueError(f"Provider must supply {key}")
    for key in (
        "weight_bytes_estimate",
        "activation_bytes_estimate",
        "workspace_bytes_estimate",
        "derived_weight_bytes_estimate",
        "resident_model_bytes",
        "workspace_limit_bytes",
        "memory_limit_bytes",
    ):
        if key in descriptor and not nonnegative(descriptor[key]):
            raise ValueError(f"{key} must be a nonnegative integer")
    workers = candidate.get("native_threads", 1)
    torch_workers = candidate.get("torch_threads", 1)
    if not positive(workers) or not positive(torch_workers):
        raise ValueError("Resource thread counts must be positive integers")
    weights = descriptor["weight_bytes_estimate"]
    activation = descriptor["activation_bytes_estimate"]
    workspace = descriptor["workspace_bytes_estimate"]
    derived = descriptor.get("derived_weight_bytes_estimate", 0)
    resident_model_bytes = max(
        resident_model_bytes, descriptor.get("resident_model_bytes", 0)
    )
    limits = cpu.get("memory_limits") or {}
    limit_values = [value for value in limits.values() if nonnegative(value)]
    if "memory_limit_bytes" in descriptor:
        limit_values.append(descriptor["memory_limit_bytes"])
    # The resident estimate may be absent or smaller than this projection.
    required = max(resident_model_bytes, weights) + derived + workspace
    limit = min(limit_values) if limit_values else None
    workspace_limit = descriptor.get("workspace_limit_bytes")
    memory_fit = None if limit is None else required <= limit
    workspace_fit = None if workspace_limit is None else workspace <= workspace_limit
    # Keep the existing provider gate authoritative for either hard constraint.
    constraint_fit = (
        False
        if memory_fit is False or workspace_fit is False
        else True
        if memory_fit is True or workspace_fit is True
        else None
    )
    working_set = weights + derived + activation + workspace
    allowed = cpu.get("logical_processors_available")
    affinity = (
        set(allowed)
        if isinstance(allowed, list) and all(nonnegative(value) for value in allowed)
        else None
    )
    diagnostics = []
    seen = set()
    for item in cpu.get("caches") or []:
        if not isinstance(item, dict):
            continue
        level, size = item.get("level"), item.get("size_bytes")
        if not positive(level) or not positive(size):
            continue
        if str(item.get("type", "")).lower() not in {"unified", "data"}:
            continue
        shared = item.get("shared_cpus")
        sharing = (
            set(shared)
            if isinstance(shared, list)
            and shared
            and all(nonnegative(value) for value in shared)
            else None
        )
        reachable = None if sharing is None or affinity is None else sharing & affinity
        if reachable == set():
            continue
        identity = (
            level,
            str(item.get("type")).lower(),
            tuple(sorted(sharing)) if sharing else None,
        )
        if identity in seen:
            continue
        seen.add(identity)
        line = item.get("line_bytes")
        line = line if positive(line) else None
        rounded = (
            sum(
                ((value + line - 1) // line) * line
                for value in (weights, derived, activation, workspace)
            )
            if line
            else working_set
        )
        contenders = (
            min(max(workers, torch_workers), len(reachable)) if reachable else None
        )
        share = size // contenders if contenders else None
        diagnostics.append(
            {
                "level": level,
                "size_bytes": size,
                "line_bytes": line,
                "shared_cpus": sorted(sharing) if sharing else None,
                "available_cpus": sorted(reachable) if reachable is not None else None,
                "possible_worker_sharers": contenders,
                "bytes_per_worker_estimate": share,
                "working_set_line_bytes_estimate": rounded,
                "fits_instance_estimate": rounded <= size,
                "fits_worker_share_estimate": None
                if share is None
                else rounded <= share,
            }
        )

    def level_summary(level):
        instances = [item for item in diagnostics if item["level"] == level]
        capacity = min((item["size_bytes"] for item in instances), default=None)
        covered = {
            processor
            for item in instances
            for processor in (item["available_cpus"] or [])
        }
        fit = (
            all(item["fits_worker_share_estimate"] is True for item in instances)
            if affinity and affinity <= covered
            else None
        )
        return capacity, fit

    l1, l1_fit = level_summary(1)
    l2, l2_fit = level_summary(2)
    llc_level = max((item["level"] for item in diagnostics), default=None)
    llc, llc_fit = level_summary(llc_level) if llc_level else (None, None)

    def core_private(item):
        shared = item["shared_cpus"]
        if not shared:
            return False
        if len(shared) == 1:
            return True
        processors = cpu.get("processors") or {}
        cores = [processors.get(str(processor), {}) for processor in shared]
        return (
            all(
                core.get("package") is not None and core.get("core") is not None
                for core in cores
            )
            and len({(core["package"], core["core"]) for core in cores}) == 1
        )

    private_l2 = [
        item["size_bytes"]
        for item in diagnostics
        if item["level"] == 2 and core_private(item)
    ]
    l3 = [item["size_bytes"] for item in diagnostics if item["level"] >= 3]
    return {
        "projection_bytes_estimate": weights,
        "activation_bytes_estimate": activation,
        "workspace_bytes_estimate": workspace,
        "resident_model_bytes": resident_model_bytes,
        "process_memory_limit_bytes": limit,
        "required_process_bytes_estimate": required,
        "derived_weight_bytes_estimate": derived,
        "workspace_limit_bytes": workspace_limit,
        "fits_workspace_limit": workspace_fit,
        "fits_memory_limit": memory_fit,
        "constraints_satisfied": constraint_fit,
        "fits_reported_process_limit": constraint_fit,
        "private_l2_bytes": min(private_l2) if private_l2 else None,
        "shared_l3_bytes_instance": min(l3) if l3 else None,
        "l1_data_bytes_instance": l1,
        "l2_bytes_instance": l2,
        "last_level_cache_level": llc_level,
        "last_level_cache_bytes_instance": llc,
        "cache_instances": diagnostics,
        "l1_cache_fit_estimate": l1_fit,
        "l2_cache_fit_estimate": l2_fit,
        "working_set_bytes_estimate": working_set,
        "cache_fit_estimate": llc_fit,
        "cache_fit_is_residency_guarantee": False,
    }


def latency_estimate(measurement, *, lower=False):
    samples = measurement.get("warm_samples_seconds", [])
    if (
        not isinstance(samples, list)
        or len(samples) < MIN_SAMPLES
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            for value in samples
        )
    ):
        return None
    median = statistics.median(samples)
    deviations = [abs(value - median) for value in samples]
    mad = statistics.median(deviations)
    if mad > median * 0.10:
        return None
    # Compare a candidate upper bound to a baseline lower bound, never to its noise.
    return max(0.0, median - 2 * mad) if lower else median + 2 * mad


def choose_candidate(candidates, *, improvement=MIN_IMPROVEMENT):
    """Choose a measured candidate only when it clears confidence and margin gates."""
    eligible = []
    for candidate in candidates:
        if candidate.get("status") != "completed" or any(
            candidate.get(flag) is False
            for flag in (
                "runtime_supported",
                "numerically_qualified",
                "eligible_for_selection",
            )
        ):
            continue
        measurement = candidate.get("measurement") or {}
        latency = latency_estimate(measurement)
        if latency is not None:
            eligible.append((latency, candidate))
    if not eligible:
        return None, {"reason": "insufficient_exact_shape_measurements", "eligible": 0}
    eligible.sort(
        key=lambda pair: (
            pair[0],
            json.dumps(pair[1].get("candidate", {}), sort_keys=True),
        )
    )
    winner_latency, winner = eligible[0]
    reference = min(
        (
            latency_estimate(item.get("measurement") or {}, lower=True)
            for _, item in eligible
            if item.get("candidate", {}).get("backend") == "reference"
        ),
        default=None,
    )
    if winner.get("candidate", {}).get("backend") == "reference":
        return None, {
            "reason": "no_measured_improvement_over_reference",
            "eligible": len(eligible),
        }
    if reference is None or winner_latency > reference * (1 - improvement):
        return None, {
            "reason": "improvement_below_conservative_margin",
            "eligible": len(eligible),
        }
    return winner, {
        "reason": "measured_exact_shape_with_confidence_margin",
        "eligible": len(eligible),
        "conservative_latency_seconds": winner_latency,
        "reference_latency_seconds": reference,
        "minimum_improvement_fraction": improvement,
    }
