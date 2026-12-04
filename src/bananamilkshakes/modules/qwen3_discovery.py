"""Metadata-only discovery for supported local Qwen3 residual checkpoints."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from ..core.qwen3 import ARCHITECTURE
from .qwen3_format4 import Format4ComponentCandidate, inspect_format4_package
from .qwen3_residual import _dense_projection, _expected_spec, validate_module_id

_COMMON_FIELDS = {
    "format",
    "kind",
    "architecture",
    "foundation",
    "foundation_fingerprint",
    "module_config",
    "tensors",
}
_V3_FIELDS = _COMMON_FIELDS | {
    "foundation_identity_fingerprint",
    "module_id",
    "parents",
}
_SAFE_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FN": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


@dataclass(frozen=True)
class ModuleCandidate:
    module_id: str | None
    suggested_id: str | None
    path: Path
    format: int
    kind: str
    parents: tuple[tuple[str, str], ...]
    parameter_count: int
    tensor_payload_bytes: int
    status: str
    reasons: tuple[str, ...] = ()

    @property
    def selectable(self) -> bool:
        return self.status == "preliminary_compatible" and self.module_id is not None


@dataclass(frozen=True)
class DiscoveryIssue:
    path: Path
    status: str
    message: str
    module_id: str | None = None


@dataclass(frozen=True)
class DiscoveryReport:
    root: Path
    candidates: tuple[ModuleCandidate, ...]
    issues: tuple[DiscoveryIssue, ...]
    format4_components: tuple[Format4ComponentCandidate, ...] = ()

    def by_id(self) -> dict[str, tuple[ModuleCandidate, ...]]:
        grouped: dict[str, list[ModuleCandidate]] = {}
        for candidate in self.candidates:
            if candidate.module_id is not None:
                grouped.setdefault(candidate.module_id, []).append(candidate)
        return {key: tuple(value) for key, value in grouped.items()}


def _candidate_paths(root: Path) -> tuple[Path, ...]:
    paths = []
    for directory in (root, root / "modules"):
        if directory.is_dir():
            paths.extend(
                path.resolve()
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() == ".safetensors"
            )
    foundation_weights = (root / "model.safetensors").resolve()
    return tuple(sorted(set(paths) - {foundation_weights}, key=lambda p: p.as_posix()))


def _header_dtype_size(name: str) -> tuple[torch.dtype, int]:
    dtype = _SAFE_DTYPES.get(name)
    if dtype is None:
        raise ValueError(f"Unsupported Safetensors dtype: {name}")
    return dtype, torch.empty((), dtype=dtype).element_size()


def _inspect_candidate(
    path: Path,
    model,
    legacy_id_map: dict[Path, str],
) -> ModuleCandidate | DiscoveryIssue:
    info = None
    module_id = None
    try:
        with safe_open(path, framework="pt", device="cpu") as sf:
            raw = (sf.metadata() or {}).get("checkpoint")
            if raw is None:
                return DiscoveryIssue(path, "unrelated", "No Qwen checkpoint metadata")
            try:
                info = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("Malformed checkpoint JSON metadata") from exc
            if not isinstance(info, dict):
                raise TypeError("Checkpoint metadata must be a JSON object")
            fmt = info.get("format")
            module_id = info.get("module_id")
            if fmt == 1:
                module_id = legacy_id_map.get(path)
            if type(fmt) is not int or fmt not in (1, 2, 3):
                return DiscoveryIssue(
                    path,
                    "unsupported",
                    f"Unsupported module format: {fmt!r}",
                    module_id if isinstance(module_id, str) else None,
                )

            if fmt == 1:
                if set(info) != _COMMON_FIELDS or info.get("kind") != "residual-swiglu":
                    raise ValueError(
                        "Unsupported or malformed format-1 residual metadata"
                    )
                module_id = legacy_id_map.get(path)
                suggested_id = re.sub(r"[^A-Za-z0-9_-]+", "-", path.stem).strip("-_")
                if suggested_id and not suggested_id[0].isalpha():
                    suggested_id = "module-" + suggested_id
                if module_id is not None:
                    module_id = validate_module_id(module_id)
                status = (
                    "preliminary_compatible" if module_id else "requires_explicit_id"
                )
                parents: tuple[tuple[str, str], ...] = ()
            elif fmt == 2:
                if (
                    set(info) != _COMMON_FIELDS | {"module_id", "parents"}
                    or info.get("kind") != "residual-swiglu-named"
                ):
                    raise ValueError(
                        "Unsupported or malformed format-2 residual metadata"
                    )
                module_id = validate_module_id(info.get("module_id"))
                suggested_id = module_id
                status = "preliminary_compatible"
                parents = _parse_parents(info.get("parents"), module_id)
            else:
                if (
                    set(info) != _V3_FIELDS
                    or info.get("kind") != "residual-swiglu-named"
                ):
                    raise ValueError(
                        "Unsupported or malformed format-3 residual metadata"
                    )
                module_id = validate_module_id(info.get("module_id"))
                suggested_id = module_id
                status = "preliminary_compatible"
                parents = _parse_parents(info.get("parents"), module_id)
                local_identity = getattr(
                    model, "_bnnms_portable_foundation_identity", None
                )
                local_identity_fingerprint = getattr(
                    model, "_bnnms_portable_foundation_identity_fingerprint", None
                )
                identity_fingerprint = info.get("foundation_identity_fingerprint")
                if (
                    info.get("foundation") != local_identity
                    or not isinstance(identity_fingerprint, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", identity_fingerprint)
                    or identity_fingerprint != local_identity_fingerprint
                ):
                    raise ValueError("Incompatible portable foundation identity")

            if info.get("architecture") != ARCHITECTURE:
                raise ValueError("Unsupported Qwen module architecture")
            if fmt in (1, 2) and info.get("foundation") != getattr(
                model, "_bnnms_foundation_identity", None
            ):
                raise ValueError("Incompatible path-sensitive foundation identity")
            if info.get("foundation_fingerprint") != getattr(
                model, "_bnnms_foundation_fingerprint", None
            ):
                raise ValueError("Incompatible dense foundation fingerprint")

            config = info.get("module_config")
            if not isinstance(config, dict) or set(config) != {
                "targets",
                "hidden_width",
                "dtype",
                "sites",
            }:
                raise ValueError("Invalid residual module configuration")
            targets, width, dtype_name, sites = (
                config["targets"],
                config["hidden_width"],
                config["dtype"],
                config["sites"],
            )
            if (
                not isinstance(targets, list)
                or not targets
                or any(not isinstance(site, str) for site in targets)
                or len(set(targets)) != len(targets)
                or type(width) is not int
                or width <= 0
                or not isinstance(dtype_name, str)
                or not dtype_name.startswith("torch.")
                or not isinstance(sites, dict)
                or set(sites) != set(targets)
            ):
                raise ValueError("Invalid residual module configuration")
            dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
            if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
                raise ValueError("Unsupported residual parameter dtype")
            expected = _expected_spec(model, targets, width, dtype)
            if info.get("tensors") != expected:
                raise ValueError("Invalid declared tensor specification")
            model_modules = dict(model.named_modules())
            for site in targets:
                base = _dense_projection(model, site)
                site_spec = {
                    "in_features": base.in_features,
                    "out_features": base.out_features,
                    "base_dtype": str(base.weight.dtype),
                }
                if sites.get(site) != site_spec:
                    raise ValueError(f"Incompatible attachment site: {site}")
                existing = model_modules.get(site)
                if (
                    existing is not None
                    and not hasattr(existing, "weight")
                    and not hasattr(existing, "base")
                ):
                    raise ValueError(f"Invalid attachment module: {site}")

            header_names = tuple(sf.keys())
            if set(header_names) != set(expected):
                raise ValueError(
                    "Safetensors header names differ from tensor specification"
                )
            parameter_count = 0
            payload_bytes = 0
            for name in header_names:
                shape = sf.get_slice(name).get_shape()
                dtype, element_size = _header_dtype_size(sf.get_slice(name).get_dtype())
                declared_shape, declared_dtype = expected[name]
                if list(shape) != declared_shape or str(dtype) != declared_dtype:
                    raise ValueError(f"Safetensors header mismatch for {name}")
                count = 1
                for dim in shape:
                    count *= dim
                parameter_count += count
                payload_bytes += count * element_size

        if fmt == 1 and module_id is None:
            return ModuleCandidate(
                None,
                suggested_id,
                path,
                fmt,
                info["kind"],
                parents,
                parameter_count,
                payload_bytes,
                status,
                ("Format 1 requires an explicit path-to-module-ID mapping",),
            )
        return ModuleCandidate(
            module_id,
            suggested_id,
            path,
            fmt,
            info["kind"],
            parents,
            parameter_count,
            payload_bytes,
            status,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        SafetensorError,
    ) as exc:
        candidate_id = module_id
        if candidate_id is None and isinstance(info, dict):
            candidate_id = info.get("module_id")
        return DiscoveryIssue(
            path,
            "invalid",
            str(exc),
            candidate_id if isinstance(candidate_id, str) else None,
        )


def module_selection_error(report: DiscoveryReport, module_id: str) -> str:
    """Explain why one requested ID cannot be selected from a discovery report."""
    rows = report.by_id().get(module_id, ())
    issues = [issue for issue in report.issues if issue.module_id == module_id]
    if len(rows) > 1 or any(row.status == "ambiguous" for row in rows):
        return (
            f"Duplicate module ID {module_id!r}; resolve it with "
            "--resolve-module ID=PATH and restart"
        )
    if rows:
        row = rows[0]
        if row.status == "requires_explicit_id":
            return (
                f"Legacy format-1 checkpoint for {module_id!r} needs an explicit "
                "--legacy-module-id ID=PATH mapping"
            )
        if row.status == "missing_dependency":
            return (
                f"Missing dependency for module {module_id!r}: {'; '.join(row.reasons)}"
            )
        if row.status == "dependency_cycle":
            return f"Dependency cycle in module {module_id!r}: {'; '.join(row.reasons)}"
        if row.reasons:
            return f"Module {module_id!r} is unavailable: {'; '.join(row.reasons)}"
        return f"Module {module_id!r} is not selectable: {row.status}"
    if issues:
        issue = issues[0]
        message = issue.message
        if issue.status == "unsupported":
            return f"Unsupported checkpoint format for module {module_id!r}: {message}"
        lowered = message.lower()
        if "path-sensitive foundation identity" in lowered:
            return f"Legacy path-sensitive identity mismatch for module {module_id!r}: {message}"
        if "foundation" in lowered or "identity" in lowered or "fingerprint" in lowered:
            return f"Incompatible foundation for module {module_id!r}: {message}"
        if "parent" in lowered or "dependenc" in lowered:
            return f"Missing or incompatible dependency for module {module_id!r}: {message}"
        return f"Malformed checkpoint for module {module_id!r}: {message}"
    suggestions = [
        row
        for row in report.candidates
        if row.suggested_id == module_id and row.status == "requires_explicit_id"
    ]
    if suggestions:
        return (
            f"Legacy format-1 checkpoint suggested as {module_id!r}; add an explicit "
            "--legacy-module-id ID=PATH mapping"
        )
    return f"Missing module {module_id!r}; use /list to inspect discovered candidates"


def resolve_format4_component(report: DiscoveryReport, selector: str):
    spec, separator, path_text = selector.partition("=")
    logical_id, slash, component_id = spec.partition("/")
    if not slash or not logical_id or not component_id:
        raise ValueError("Format-4 selector must be LOGICAL/COMPONENT[=PATH]")
    path = None
    if separator:
        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = report.root / path
        path = path.resolve()
    matches = [
        item
        for item in report.format4_components
        if item.logical_module_id == logical_id
        and item.component_id == component_id
        and (path is None or item.path == path)
    ]
    if len(matches) != 1:
        if not matches:
            raise ValueError(f"No discovered format-4 provider matches {selector!r}")
        raise ValueError(
            f"Duplicate format-4 provider {spec!r}; select one with {spec}=PATH"
        )
    return matches[0]


def _parse_parents(raw, module_id: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list):
        raise TypeError("Invalid required parent list")
    parents = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"module_id", "fingerprint"}:
            raise ValueError("Invalid required parent record")
        parent_id = validate_module_id(item["module_id"])
        fingerprint = item["fingerprint"]
        if (
            parent_id == module_id
            or parent_id in seen
            or not isinstance(fingerprint, str)
            or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
        ):
            raise ValueError("Invalid, duplicate, or self-referential parent")
        seen.add(parent_id)
        parents.append((parent_id, fingerprint))
    return tuple(parents)


def discover_qwen3_modules(
    foundation_path: str | Path,
    model,
    *,
    legacy_id_map: dict[str | Path, str] | None = None,
    registered_modules: dict[str, str | Path] | None = None,
    resolved_duplicates: dict[str, str | Path] | None = None,
) -> DiscoveryReport:
    """Inspect immediate Safetensors headers without reading tensor payloads."""
    root = Path(foundation_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    id_map = {
        Path(path).expanduser().resolve(): validate_module_id(module_id)
        for path, module_id in (legacy_id_map or {}).items()
    }
    registered = {
        module_id: Path(path).expanduser().resolve()
        for module_id, path in (registered_modules or {}).items()
    }
    resolutions = {
        module_id: Path(path).expanduser().resolve()
        for module_id, path in (resolved_duplicates or {}).items()
    }
    candidates = []
    issues = []
    format4_components = []
    for path in _candidate_paths(root):
        try:
            with safe_open(path, framework="pt", device="cpu") as sf:
                metadata = sf.metadata() or {}
            if metadata.get("bnnms.format") == "4":
                _, found = inspect_format4_package(path, model)
                format4_components.extend(found)
                continue
            if "bnnms.format" in metadata:
                issues.append(
                    DiscoveryIssue(
                        path,
                        "unsupported",
                        f"Unsupported BNNMS Safetensors format: {metadata['bnnms.format']!r}",
                    )
                )
                continue
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            SafetensorError,
        ) as exc:
            issues.append(DiscoveryIssue(path, "invalid", str(exc)))
            continue
        inspected = _inspect_candidate(path, model, id_map)
        if isinstance(inspected, DiscoveryIssue):
            issues.append(inspected)
        else:
            candidates.append(inspected)

    groups: dict[str, list[int]] = {}
    for index, candidate in enumerate(candidates):
        if candidate.module_id is not None:
            groups.setdefault(candidate.module_id, []).append(index)
    used_resolutions = set()
    for module_id, indexes in groups.items():
        registered_path = registered.get(module_id)
        if registered_path is not None:
            for index in indexes:
                item = candidates[index]
                status = (
                    "already_registered" if item.path == registered_path else "conflict"
                )
                candidates[index] = replace(
                    item,
                    status=status,
                    reasons=(
                        "Same module ID is already registered at this path"
                        if status == "already_registered"
                        else "Discovered module conflicts with explicit registration",
                    ),
                )
            if registered_path not in {candidates[index].path for index in indexes}:
                issues.append(
                    DiscoveryIssue(
                        registered_path,
                        "conflict",
                        f"Explicit registration conflicts with discovered ID {module_id}",
                    )
                )
            continue
        if len(indexes) < 2:
            continue
        selected_path = resolutions.get(module_id)
        matching = [
            index for index in indexes if candidates[index].path == selected_path
        ]
        if len(matching) == 1:
            used_resolutions.add(module_id)
            chosen = matching[0]
            for index in indexes:
                item = candidates[index]
                candidates[index] = replace(
                    item,
                    status=(
                        "preliminary_compatible"
                        if index == chosen
                        else "duplicate_excluded"
                    ),
                    reasons=()
                    if index == chosen
                    else (f"Duplicate ID resolved to {candidates[chosen].path}",),
                )
        else:
            for index in indexes:
                candidates[index] = replace(
                    candidates[index],
                    status="ambiguous",
                    reasons=(
                        "Duplicate module ID; resolve explicitly before selection",
                    ),
                )

    for path in id_map:
        if not any(item.path == path and item.format == 1 for item in candidates):
            issues.append(
                DiscoveryIssue(
                    path,
                    "unmatched_mapping",
                    "Format-1 ID mapping did not match a discovered format-1 checkpoint",
                )
            )
    for module_id, path in resolutions.items():
        if module_id not in used_resolutions:
            issues.append(
                DiscoveryIssue(
                    path,
                    "unmatched_resolution",
                    f"Resolution for {module_id} did not choose among duplicate candidates",
                )
            )
    available = {
        candidate.module_id
        for candidate in candidates
        if candidate.status in {"preliminary_compatible", "already_registered"}
    } | registered.keys()
    for index, candidate in enumerate(candidates):
        if candidate.status != "preliminary_compatible":
            continue
        missing = [parent for parent, _ in candidate.parents if parent not in available]
        if missing:
            candidates[index] = replace(
                candidate,
                status="missing_dependency",
                reasons=(f"Missing parent module(s): {', '.join(sorted(missing))}",),
            )

    graph = {
        candidate.module_id: tuple(parent for parent, _ in candidate.parents)
        for candidate in candidates
        if candidate.status == "preliminary_compatible" and candidate.module_id
    }
    visiting: set[str] = set()
    visited: set[str] = set()
    cycle_ids: set[str] = set()

    def visit(module_id: str, stack: tuple[str, ...] = ()):
        if module_id in visiting:
            cycle_ids.update(stack[stack.index(module_id) :])
            return
        if module_id in visited:
            return
        visiting.add(module_id)
        for parent_id in graph.get(module_id, ()):
            if parent_id in graph:
                visit(parent_id, stack + (module_id,))
        visiting.remove(module_id)
        visited.add(module_id)

    for module_id in graph:
        visit(module_id)
    if cycle_ids:
        for index, candidate in enumerate(candidates):
            if candidate.module_id in cycle_ids:
                candidates[index] = replace(
                    candidate,
                    status="dependency_cycle",
                    reasons=("Dependency cycle detected",),
                )

    return DiscoveryReport(
        root,
        tuple(sorted(candidates, key=lambda item: item.path.as_posix())),
        tuple(sorted(issues, key=lambda item: (item.path.as_posix(), item.status))),
        tuple(
            sorted(
                format4_components,
                key=lambda row: (
                    row.logical_module_id,
                    row.component_id,
                    row.component_identity_sha256,
                    row.path.as_posix(),
                ),
            )
        ),
    )


def validate_discovered_selection(
    report: DiscoveryReport,
    module_ids,
    *,
    registered_ids=(),
) -> tuple[ModuleCandidate, ...]:
    ids = tuple(module_ids)
    if any(not isinstance(module_id, str) for module_id in ids) or len(set(ids)) != len(
        ids
    ):
        raise ValueError("Selected module IDs must be unique strings")
    grouped = report.by_id()
    selected = []
    for module_id in ids:
        rows = grouped.get(module_id, ())
        if module_id in registered_ids:
            continue
        eligible = [row for row in rows if row.selectable]
        if len(eligible) != 1:
            raise ValueError(module_selection_error(report, module_id))
        selected.append(eligible[0])
    selected_ids = set(ids) | set(registered_ids)
    for candidate in selected:
        missing = [
            parent for parent, _ in candidate.parents if parent not in selected_ids
        ]
        if missing:
            raise ValueError(
                f"Module {candidate.module_id!r} requires explicitly selected parent(s): {', '.join(sorted(missing))}"
            )
    by_id = {candidate.module_id: candidate for candidate in selected}
    ordered = []
    visited = set()

    def append(candidate: ModuleCandidate):
        if candidate.module_id in visited:
            return
        visited.add(candidate.module_id)
        for parent_id, _ in candidate.parents:
            if parent_id in by_id:
                append(by_id[parent_id])
        ordered.append(candidate)

    for candidate in selected:
        append(candidate)
    return tuple(ordered)


class SelectionCancelled(Exception):
    """Interactive module selection was cancelled by the user."""


def select_modules_interactively(
    report: DiscoveryReport, *, input_fn=input, out=print, registered_ids=()
) -> tuple[str, ...]:
    while True:
        out("Available discovered modules:")
        for candidate in report.candidates:
            module = (
                candidate.module_id
                or f"unmapped ({candidate.suggested_id or 'no suggestion'})"
            )
            parents = ", ".join(parent for parent, _ in candidate.parents) or "none"
            out(
                f"  {module}: format {candidate.format}, parents={parents}, "
                f"payload={candidate.tensor_payload_bytes:,} bytes, status={candidate.status}"
            )
        for candidate in report.format4_components:
            requires = (
                ", ".join(
                    f"{item['logical_module_id']}/{item['component_id']}"
                    for item in candidate.dependencies
                )
                or "none"
            )
            out(
                f"  {candidate.logical_module_id}/{candidate.component_id}: format 4, "
                f"type={candidate.component_type}, requires={requires}, "
                f"payload={candidate.tensor_payload_bytes:,} bytes, status={candidate.status}, "
                f"path={candidate.path}"
            )
        for issue in report.issues:
            out(f"  excluded {issue.path.name}: {issue.status}: {issue.message}")
        out(
            "Enter module IDs and/or LOGICAL/COMPONENT selectors separated by spaces or commas; "
            "empty selects the foundation only; q cancels."
        )
        try:
            line = input_fn("modules> ").strip()
        except EOFError as exc:
            raise SelectionCancelled(
                "Module selection ended before a choice was made"
            ) from exc
        if line.lower() in {"q", "quit", "cancel"}:
            raise SelectionCancelled("Module selection cancelled")
        ids = tuple(part for part in re.split(r"[\s,]+", line) if part)
        try:
            module_ids = tuple(item for item in ids if "/" not in item)
            component_ids = tuple(item for item in ids if "/" in item)
            validate_discovered_selection(
                report, module_ids, registered_ids=registered_ids
            )
            for selector in component_ids:
                resolve_format4_component(report, selector)
            return ids
        except ValueError as exc:
            out(
                f"Invalid selection: {exc}; correct the selection or enter q to cancel."
            )
