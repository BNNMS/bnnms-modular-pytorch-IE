"""Shared, architecture-independent CLI presentation helpers."""

from __future__ import annotations

import json
import sys


def emit(payload, *, mode="human", lines=(), stream=None):
    """Render one result without mixing human text into JSON output."""
    if mode == "json":
        print(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
            file=stream or sys.stdout,
        )
    elif mode == "debug":
        print(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
            file=stream or sys.stderr,
        )
    else:
        for line in lines:
            print(line, file=stream or sys.stderr)


def add_output_mode_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--debug", action="store_true", help="Write detailed diagnostics to stderr"
    )
    group.add_argument(
        "--json",
        action="store_true",
        help="Write a machine-readable JSON result to stdout",
    )


def output_mode(args):
    return "json" if args.json else "debug" if args.debug else "human"


def execution_plan_explanation(
    plans,
    *,
    hardware_compatible=None,
    prompt_rows=None,
    generation_tokens=None,
    architecture=None,
    current_dependencies=None,
    include_debug=False,
):
    """Reduce saved plan records to a concise, optionally filtered summary."""
    matches = []
    legacy_count = 0
    for plan_id, record in (plans or {}).items():
        if not isinstance(record, dict):
            continue
        record_arch = record.get("architecture")
        if architecture and record_arch != architecture:
            continue
        candidate = record.get("candidate") or {}
        decision = candidate.get("decision") if isinstance(candidate, dict) else None
        assumptions = (decision or {}).get("assumptions") or {}
        if decision is None:
            legacy_count += 1
            continue
        if prompt_rows is not None and assumptions.get("prompt_rows") != prompt_rows:
            continue
        if (
            generation_tokens is not None
            and assumptions.get("expected_generation_tokens") != generation_tokens
        ):
            continue
        matches.append((plan_id, record, decision, assumptions))
    matches.sort(
        key=lambda item: (
            item[3].get("prompt_rows", 0),
            item[3].get("expected_generation_tokens", 0),
            item[0],
        )
    )
    summarized = []
    for plan_id, record, decision, assumptions in matches:
        config = decision.get("configuration") or {}
        coverage = decision.get("coverage") or {}
        phase = decision.get("phase_recommendations") or {}
        dependencies = record.get("dependencies") or {}
        stale = bool(
            current_dependencies
            and any(
                current_dependencies.get(key) != value
                for key, value in dependencies.items()
                if key in current_dependencies
                and current_dependencies.get(key) is not None
            )
        )
        summary = {
            "plan_id": plan_id,
            "architecture": record.get("architecture"),
            "status": "stale" if stale else decision.get("status", "stale"),
            "backend": config.get("backend"),
            "native_threads": config.get("native_threads"),
            "torch_threads": config.get("torch_threads"),
            "torch_interop_threads": config.get("torch_interop_threads"),
            "prompt_rows": assumptions.get("prompt_rows"),
            "prefill_measurement_rows": assumptions.get("prefill_measurement_rows"),
            "expected_generation_tokens": assumptions.get("expected_generation_tokens"),
            "measurement_coverage": coverage,
            "hardware_compatibility": (
                "stale"
                if stale
                else "compatible"
                if hardware_compatible is True
                else "incompatible"
                if hardware_compatible is False
                else "not_checked"
            ),
            "independent_phase_recommendations": {
                name: {
                    "backend": (value.get("configuration") or {}).get("backend"),
                    "native_threads": (value.get("configuration") or {}).get(
                        "native_threads"
                    ),
                    "torch_threads": (value.get("configuration") or {}).get(
                        "torch_threads"
                    ),
                }
                for name, value in phase.items()
            },
            "reason": decision.get("rationale"),
            "decision_reason": decision.get("decision_reason"),
            "decision_reasons": decision.get("decision_reasons", []),
            "session_estimate": decision.get("session_estimate"),
        }
        if include_debug:
            summary["decision"] = decision
            summary["dependencies"] = record.get("dependencies", {})
            summary["shape_class"] = record.get("shape_class", {})
        summarized.append(summary)
    return {
        "status": "matched" if summarized else "no_matching_session_plan",
        "plan_count": len(summarized),
        "legacy_phase_plan_count": legacy_count,
        "plans": summarized,
    }


def execution_plan_summary_lines(report):
    plans = report.get("plans") or []
    if not plans:
        legacy = report.get("legacy_phase_plan_count", 0)
        if legacy:
            return [
                f"Execution plan: no joint decision ({legacy} legacy phase record(s)).",
                "Re-run adaptive profile-only planning to reuse existing measurements.",
            ]
        return ["Execution plan: no matching saved session decision."]
    if len(plans) > 1:
        lines = [
            f"Execution plans: {len(plans)} saved session decisions.",
            "Use --planner-prefill-rows and --planner-generation-tokens to select one.",
        ]
        for plan in plans[:3]:
            config = plan.get("backend") or "existing backend"
            lines.append(
                f"  {plan.get('status')}: rows={plan.get('prompt_rows')}, "
                f"generation={plan.get('expected_generation_tokens')}, "
                f"{config} {plan.get('native_threads')}:{plan.get('torch_threads')}"
            )
        return lines
    plan = plans[0]
    labels = {
        "optimized": "optimized",
        "baseline_retained": "baseline retained",
        "insufficient": "insufficient evidence",
    }
    lines = [f"Execution plan: {labels.get(plan['status'], plan['status'])}"]
    if plan.get("backend"):
        lines.extend(
            (
                f"Backend: {plan['backend']}",
                f"Native workers: {plan.get('native_threads')}",
                f"PyTorch threads: {plan.get('torch_threads')}",
                f"Inter-op threads: {plan.get('torch_interop_threads')}",
            )
        )
    coverage = plan["measurement_coverage"]
    measurement_line = (
        f"Measurements: {coverage.get('completed', 0)}/"
        f"{coverage.get('required', 0)} completed"
    )
    lines.extend(
        (
            f"Prefill rows: {plan.get('prompt_rows')} (measured class {plan.get('prefill_measurement_rows')})",
            f"Expected generation tokens: {plan.get('expected_generation_tokens')}",
            measurement_line,
            f"Hardware compatibility: {plan.get('hardware_compatibility')}",
        )
    )
    winners = plan.get("independent_phase_recommendations") or {}
    if winners:
        lines.append("Independent phase recommendations:")
        for phase in ("prefill", "decode"):
            item = winners.get(phase)
            if item:
                lines.append(
                    f"  {phase.title()}: {item.get('backend')} "
                    f"{item.get('native_threads')}:{item.get('torch_threads')}"
                )
    reason = (report["plans"][0].get("decision_reason") or "").replace("_", " ")
    if reason and report["plans"][0].get("status") == "insufficient":
        lines.append(f"Evidence status: {reason}.")
    if plan.get("reason"):
        lines.append(f"Reason: {plan['reason']}")
    return lines


def profile_run_lines(result):
    if result.get("status") == "disabled":
        return ["[Hardware] Profiling disabled."]
    counts = result.get("measurement_counts", {})
    created = result.get("hardware_status") == "missing"
    invalidated = result.get("invalidated_measurements", {})
    reused = counts.get("reused_completed", 0)
    refreshed = counts.get("newly_completed", 0)
    incomplete = sum(
        counts.get(key, 0)
        for key in (
            "failed",
            "timed_out",
            "unsupported",
            "skipped",
            "not_run",
            "cached_failed",
            "cached_timed_out",
            "cached_unsupported",
            "cached_skipped",
            "cached_not_run",
        )
    )
    lines = []
    unavailable = result.get("persistence_status", "available") != "available"
    if unavailable:
        lines.append(
            "[Hardware] Profile storage unavailable; using in-memory settings."
        )
    elif invalidated:
        dependencies = {name for names in invalidated.values() for name in names}
        if "cpu_environment_fingerprint" in dependencies:
            lines.append("[Hardware] CPU affinity or availability changed.")
        elif "hardware_fingerprint" in dependencies:
            lines.append("[Hardware] CPU or memory hardware changed.")
        elif "software_fingerprint" in dependencies:
            lines.append("[Hardware] Kernel software compatibility changed.")
        lines.append(
            f"[Hardware] Reused {reused} measurement(s); refreshed {refreshed}."
        )
    elif created and incomplete:
        lines.append("[Hardware] Profile saved with incomplete measurements.")
    elif result.get("status") == "hit" and incomplete:
        lines.append(
            "[Hardware] Compatible profile loaded with incomplete measurements."
        )
    elif result.get("status") == "hit":
        lines.append("[Hardware] Compatible profile loaded.")
    elif created:
        lines.append("[Hardware] Profile created successfully.")
    elif incomplete:
        lines.append("[Hardware] Profile saved with incomplete measurements.")
    else:
        lines.append("[Hardware] Profile refreshed.")
    if incomplete:
        totals = (
            ("completed", reused + refreshed),
            ("timed out", counts.get("timed_out", 0)),
            ("failed", counts.get("failed", 0)),
            ("unsupported", counts.get("unsupported", 0)),
            ("skipped", counts.get("skipped", 0)),
            ("not run", counts.get("not_run", 0)),
            ("cached timeout", counts.get("cached_timed_out", 0)),
            ("cached failure", counts.get("cached_failed", 0)),
            ("cached unsupported", counts.get("cached_unsupported", 0)),
            ("cached skipped", counts.get("cached_skipped", 0)),
            ("cached not run", counts.get("cached_not_run", 0)),
        )
        lines.append(
            "[Hardware] "
            + ", ".join(
                f"{count} {label}"
                for label, count in totals
                if count or label == "completed"
            )
            + "."
        )
    return lines[:5]


def hardware_summary_lines(result):
    current = result.get("current", {})
    cpu = current.get("cpu", {})
    total = len(cpu.get("logical_processors") or [])
    available = len(cpu.get("logical_processors_available") or [])
    physical = cpu.get("physical_cores")
    physical_available = cpu.get("physical_cores_available")
    core_total = physical if physical is not None else total or None
    core_available = physical_available if physical_available is not None else available
    status = (
        "Compatible"
        if result.get("compatible")
        else str(result.get("status", "unknown")).replace("_", " ").title()
    )
    lines = [f"Hardware profile: {status}"]
    name = (
        cpu.get("model_name")
        or cpu.get("vendor")
        or cpu.get("architecture")
        or "Unknown CPU"
    )
    lines.append(f"CPU: {name}")
    lines.append(
        "Available cores: "
        + (
            f"{core_available}/{core_total}"
            if core_total
            else str(core_available or "unknown")
        )
    )
    caches = current.get("cpu", {}).get("caches") or []
    for level in sorted(
        {item.get("level") for item in caches if item.get("level") is not None}
    ):
        groups = {}
        for cache in caches:
            if cache.get("level") == level:
                groups.setdefault(cache.get("type", "unknown"), []).append(cache)
        details = []
        for kind, peers in groups.items():
            sizes = {item.get("size_bytes") for item in peers}
            suffix = "" if kind == "unified" else f" {kind}"
            if len(sizes) == 1 and None not in sizes:
                size = next(iter(sizes))
                unit, value = (
                    ("MiB", size / 1024**2) if size >= 1024**2 else ("KiB", size / 1024)
                )
                details.append(f"{len(peers)} × {value:g} {unit}{suffix}")
            else:
                details.append(f"{len(peers)} {kind} instance(s)")
        lines.append(f"L{level} cache: " + "; ".join(details))
    records = result.get("kernel_records", {})
    statuses = {}
    for record in records.values():
        if isinstance(record, dict):
            value = record.get("status", "unknown")
            statuses[value] = statuses.get(value, 0) + 1
    labels = {
        "completed": "completed",
        "timed_out": "timed out",
        "failed": "failed",
        "unsupported": "unsupported",
        "skipped": "skipped",
        "not_run_budget_exhausted": "not run",
        "incomplete": "incomplete",
    }
    measurement_line = (
        ", ".join(
            f"{statuses[key]} {labels.get(key, key.replace('_', ' '))}"
            for key in sorted(statuses)
        )
        or "none"
    )
    lines.append(f"Kernel measurements: {measurement_line}")
    accelerator = current.get("accelerators", {})
    lines.append(
        "Accelerator discovery: Deferred"
        if accelerator.get("status") == "not_probed"
        else f"Accelerator discovery: {accelerator.get('backend', accelerator.get('status', 'unknown'))}"
    )
    return lines


def inference_summary(stats):
    tokens = stats.get("generated_tokens", 0)
    duration = stats.get("total_generation_seconds")
    if duration is None:
        return ["[Inference] Startup complete."]
    lines = []
    if stats.get("shared_activation_quantization"):
        lines.append("[Engine] Shared activation quantization enabled.")
    lines.append(f"[Inference] Generated {tokens} token(s) in {duration:.2f}s.")
    return lines
