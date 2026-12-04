"""BitNet workload shapes, backend candidates, and ISA qualification policy."""

from __future__ import annotations

from bananamilkshakes.runtime.execution_planner import (
    WORKLOAD_SCHEMA_VERSION,
    WorkloadDescriptor,
    resource_estimate,
    workload_id,
)


def bitnet_resource_estimate(descriptor, candidate, cpu, *, resident_model_bytes=0):
    """Supply BitNet storage estimates to architecture-independent constraints."""
    rows, inputs, outputs = (
        descriptor["input_rows"],
        descriptor["input_width"],
        descriptor["output_width"],
    )
    workers = candidate.get("native_threads", 1)
    if any(
        type(value) is not int or value <= 0
        for value in (rows, inputs, outputs, workers)
    ):
        raise ValueError(
            "BitNet resource dimensions and workers must be positive integers"
        )
    for key in (
        "weight_bytes_estimate",
        "activation_bytes_estimate",
        "workspace_bytes_estimate",
        "derived_weight_bytes_estimate",
    ):
        if key in descriptor and (
            type(descriptor[key]) is not int or descriptor[key] < 0
        ):
            raise ValueError(f"{key} must be a nonnegative integer")
    weights = ((outputs + 3) // 4) * inputs
    workspace = (rows * inputs * 4 + rows * outputs * 18) * workers
    derived = 0
    backend = candidate.get("backend", "")
    if backend == "reference":
        workspace += inputs * outputs * 2
    if "lut" in backend:
        groups = (inputs + 2) // 3
        if "shared" in backend or "preindexed" in backend:
            workspace += min(rows, 4) * groups * 27 * 8
        else:
            workspace += workers * 27 * 8
        if "preindexed" in backend:
            derived = outputs * groups
    estimates = {
        "weight_bytes_estimate": weights,
        "activation_bytes_estimate": rows * inputs * 2,
        "workspace_bytes_estimate": workspace,
        "derived_weight_bytes_estimate": derived,
    }
    resources = descriptor | {
        key: max(value, descriptor.get(key, 0)) for key, value in estimates.items()
    }
    result = resource_estimate(
        resources, candidate, cpu, resident_model_bytes=resident_model_bytes
    )
    # Preserve the provider's public packed-layout diagnostic for saved reports.
    return result | {
        "packed_projection_bytes_estimate": result["projection_bytes_estimate"]
    }


def bitnet_workloads(model, prompt_rows):
    """Describe projections using a reusable power-of-two prefill row class."""
    hidden = model.config.hidden_size
    maximum = getattr(model.config, "max_position_embeddings", prompt_rows)
    if prompt_rows < 1 or prompt_rows > maximum:
        raise ValueError("Planner prompt rows are outside the model context")
    prefill_rows = min(1 << (int(prompt_rows) - 1).bit_length(), maximum)
    shapes = {}
    for module in model.modules():
        if module.__class__.__name__ != "BitLinear":
            continue
        in_features, out_features = module.in_features, module.out_features
        if max(in_features, out_features) <= hidden // 2:
            family = "small"
        elif out_features > hidden * 2 or in_features > hidden * 2:
            family = "feed_forward"
        else:
            family = "attention"
        key = (family, in_features, out_features)
        shapes[key] = shapes.get(key, 0) + 1
    result = []
    for (family, in_features, out_features), projection_count in sorted(shapes.items()):
        for phase, rows in (("decode", 1), ("prefill", prefill_rows)):
            descriptor = WorkloadDescriptor(
                schema_version=WORKLOAD_SCHEMA_VERSION,
                architecture=model.architecture,
                operator_family="bitlinear_" + family,
                weight_representation="microsoft_packed_ternary",
                layout_version=1,
                input_width=in_features,
                output_width=out_features,
                activation_representation="bitnet_fixed_point_v1",
                accumulation="int64_exact",
                input_rows=rows,
                input_row_class=f"up_to_{rows}",
                phase=phase,
                projection_count=projection_count,
            ).to_dict()
            result.append((workload_id(descriptor), descriptor))
    return result


def candidate_configurations(cpu, *, experimental=False):
    """Return a small supported set; experimental kernels are never implicit."""
    available = cpu.get("logical_processors_available") or []
    logical_limit = max(1, len(available))
    physical_limit = cpu.get("physical_cores_available") or logical_limit
    worker_choices = {
        1,
        min(2, physical_limit),
        min(4, physical_limit),
        min(8, logical_limit),
    }
    torch_choices = sorted({1, min(2, logical_limit)})
    candidates = [
        {"backend": backend, "native_threads": 1, "torch_threads": torch_threads}
        for backend in ("reference", "packed-scalar")
        for torch_threads in torch_choices
    ]
    if _isa_supported(cpu, "avx2"):
        for workers in sorted(worker_choices):
            candidates.append(
                {
                    "backend": "packed-avx2-threaded",
                    "native_threads": workers,
                    "torch_threads": 1,
                }
            )
        if len(torch_choices) > 1:
            candidates.append(
                {
                    "backend": "packed-avx2-threaded",
                    "native_threads": min(4, physical_limit),
                    "torch_threads": torch_choices[-1],
                }
            )
    if (
        experimental
        and _isa_supported(cpu, "avx512f")
        and _isa_supported(cpu, "avx512_vnni")
    ):
        # Experimental kernels require an explicit provider request and separate qualification.
        candidates.append(
            {
                "backend": "packed-avx512-threaded",
                "native_threads": min(4, logical_limit),
                "torch_threads": 1,
            }
        )
    unique = {tuple(sorted(candidate.items())): candidate for candidate in candidates}
    return [
        candidate | {"torch_interop_threads": 1}
        for _, candidate in sorted(unique.items())
    ]


def eligible_configurations(cpu, *, experimental=False):
    """Mark runtime support and project qualification separately from measurements."""
    result = []
    for candidate in candidate_configurations(cpu, experimental=experimental):
        backend = candidate["backend"]
        supported = (
            backend in {"reference", "packed-scalar"}
            or (backend == "packed-avx2-threaded" and _isa_supported(cpu, "avx2"))
            or (
                backend == "packed-avx512-threaded"
                and _isa_supported(cpu, "avx512f")
                and _isa_supported(cpu, "avx512_vnni")
            )
        )
        experimental_backend = backend not in {
            "reference",
            "packed-scalar",
            "packed-avx2-threaded",
        }
        result.append(
            candidate
            | {
                "runtime_supported": supported,
                "numerically_qualified": supported and not experimental_backend,
                "experimentally_available": experimental_backend,
                "performance_measured": False,
                "eligible_for_evaluation": supported and not experimental_backend,
                "eligible_for_selection": False,
            }
        )
    return result


def _isa_supported(cpu, feature):
    if feature not in (cpu.get("runtime_isa") or []):
        return False
    if feature.startswith("avx512"):
        return cpu.get("vector_state", {}).get("avx512_os_state") == "supported"
    if feature == "avx2":
        return cpu.get("vector_state", {}).get("avx_os_state") == "supported"
    return True
