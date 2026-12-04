"""Independent reader and identity implementation for Qwen3 format-4 packages."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save
from torch.nn import functional as F

from ..core.qwen3 import (
    ARCHITECTURE,
    TOKENIZER_ASSETS,
    canonical_qwen3_json,
    qwen3_portable_identity_fingerprint,
)
from .qwen3_residual import ResidualBranch

FORMAT = 4
KIND = "typed-component-container"
RESIDUAL = "qwen3.residual_swiglu_collection"
EOS = "qwen3.eos_logit_residual"
IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_DTYPES = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
}
_TOP = {
    "format",
    "kind",
    "architecture",
    "foundation_identity",
    "foundation_identity_fingerprint",
    "logical_module_id",
    "components",
    "executable_module_identity_sha256",
    "qualification",
    "provenance",
}
_COMPONENT = {
    "component_id",
    "component_type",
    "component_type_version",
    "tensor_namespace",
    "tensor_fingerprint",
    "component_identity_sha256",
    "dependencies",
    "execution",
}
_DEPENDENCY = {
    "logical_module_id",
    "component_id",
    "component_type",
    "component_type_version",
    "reference_kind",
    "component_identity_sha256",
    "tensor_fingerprint",
    "legacy_reference",
}
_EXECUTION_RESIDUAL = {
    "sites",
    "activation",
    "operation",
    "parameter_dtype",
    "input_conversion",
    "delta_conversion",
    "accumulation",
}
_EXECUTION_EOS = {
    "hidden_source": "Qwen3Model.norm.last_hidden_state",
    "hidden_dtype": "torch.bfloat16",
    "compute_dtype": "torch.float32",
    "operation": "F.linear(hidden, vector[None,:], bias[None])",
    "vector_dtype": "torch.float32",
    "bias_dtype": "torch.float32",
    "target_token_id": 151645,
    "input_logits_dtype": "torch.bfloat16",
    "output_logits_dtype": "torch.float32",
    "modify_only_target_logit": True,
}
_ACTIVE_COMPONENTS: ContextVar[tuple[object, dict] | None] = ContextVar(
    "qwen3_format4_execution", default=None
)


@contextmanager
def format4_execution(owner: object, components: dict):
    token = _ACTIVE_COMPONENTS.set((owner, components))
    try:
        yield
    finally:
        _ACTIVE_COMPONENTS.reset(token)


def active_format4_components(owner: object) -> dict:
    current = _ACTIVE_COMPONENTS.get()
    if current is None or current[0] is not owner:
        return {}
    return current[1]


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _hash(value: object, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Malformed format-4 {field}")
    return value


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Malformed format-4 {field}")
    return value


def _no_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate format-4 JSON key: {key}")
        result[key] = value
    return result


def _strict_json(raw: str) -> dict:
    def reject_constant(value):
        raise ValueError(f"Invalid format-4 JSON constant: {value}")

    metadata = json.loads(
        raw,
        object_pairs_hook=_no_duplicate_pairs,
        parse_constant=reject_constant,
    )
    if not isinstance(metadata, dict):
        raise TypeError("Format-4 metadata must be a JSON object")
    if canonical_qwen3_json(metadata).decode("utf-8") != raw:
        raise ValueError("Format-4 metadata JSON is not canonical")
    return metadata


def tensor_fingerprint(tensors: dict[str, torch.Tensor]) -> str:
    """Use the legacy per-tensor Safetensors digest on component-local names."""
    digest = sha256()
    for name, tensor in sorted(tensors.items()):
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Invalid format-4 tensor fingerprint input")
        digest.update(save({name: tensor.detach().cpu().contiguous()}))
    return digest.hexdigest()


def component_identity(component: dict) -> str:
    preimage = {
        "identity_format": 1,
        "component_type": component["component_type"],
        "component_type_version": component["component_type_version"],
        "tensor_fingerprint": component["tensor_fingerprint"],
        "execution": component["execution"],
    }
    return _sha(canonical_qwen3_json(preimage))


def _executable_dependency(dependency: dict) -> dict:
    return {
        key: dependency[key]
        for key in (
            "logical_module_id",
            "component_id",
            "component_type",
            "component_type_version",
            "reference_kind",
            "component_identity_sha256",
            "tensor_fingerprint",
        )
    }


def executable_module_identity(metadata: dict) -> str:
    components = [
        {
            "component_id": component["component_id"],
            "component_identity_sha256": component["component_identity_sha256"],
            "dependencies": [
                _executable_dependency(item) for item in component["dependencies"]
            ],
        }
        for component in metadata["components"]
    ]
    preimage = {
        "identity_format": 1,
        "architecture": metadata["architecture"],
        "foundation_identity_fingerprint": metadata["foundation_identity_fingerprint"],
        "logical_module_id": metadata["logical_module_id"],
        "components": components,
    }
    return _sha(canonical_qwen3_json(preimage))


def active_composition_identity(
    components, foundation_identity_fingerprint: str
) -> str:
    """Hash only active component records, independent of containing packages."""
    rows = sorted(
        components,
        key=lambda item: (item["logical_module_id"], item["component_id"]),
    )
    preimage = {
        "identity_format": 1,
        "architecture": ARCHITECTURE,
        "foundation_identity_fingerprint": foundation_identity_fingerprint,
        "components": [
            {
                "logical_module_id": component["logical_module_id"],
                "component_id": component["component_id"],
                "component_identity_sha256": component["component_identity_sha256"],
                "dependencies": [
                    _executable_dependency(dependency)
                    for dependency in component["dependencies"]
                ],
            }
            for component in rows
        ],
    }
    return _sha(canonical_qwen3_json(preimage))


def _validate_foundation_identity(identity: dict) -> None:
    fields = {
        "format",
        "architecture",
        "model_type",
        "config",
        "config_sha256",
        "weight_files",
        "tokenizer_assets",
        "dense_fingerprint",
    }
    if not isinstance(identity, dict) or set(identity) != fields:
        raise ValueError("Malformed portable foundation identity fields")
    if (
        type(identity["format"]) is not int
        or identity["format"] != 1
        or identity["architecture"] != ARCHITECTURE
        or identity["model_type"] != "qwen3"
    ):
        raise ValueError("Unsupported portable foundation identity")
    if not isinstance(identity["config"], dict):
        raise TypeError("Malformed portable foundation configuration")
    if _sha(canonical_qwen3_json(identity["config"])) != _hash(
        identity["config_sha256"], "configuration hash"
    ):
        raise ValueError("Portable foundation configuration hash mismatch")
    if identity["config"].get("model_type") != "qwen3":
        raise ValueError("Portable foundation configuration is not Qwen3")
    weights = identity["weight_files"]
    if (
        not isinstance(weights, list)
        or len(weights) != 1
        or weights[0]
        != {
            "name": "model.safetensors",
            "sha256": weights[0].get("sha256")
            if isinstance(weights[0], dict)
            else None,
        }
    ):
        raise ValueError("Unsupported portable foundation weight layout")
    _hash(weights[0]["sha256"], "foundation weight hash")
    assets = identity["tokenizer_assets"]
    if not isinstance(assets, list):
        raise TypeError("Malformed tokenizer asset list")
    names = [item.get("name") if isinstance(item, dict) else None for item in assets]
    expected_order = [name for name in TOKENIZER_ASSETS if name in names]
    if names != expected_order or len(names) != len(set(names)):
        raise ValueError("Tokenizer assets are not in unique allowlist order")
    for item in assets:
        if not isinstance(item, dict) or set(item) != {"name", "sha256"}:
            raise ValueError("Malformed tokenizer asset record")
        if item["name"] not in TOKENIZER_ASSETS:
            raise ValueError("Unsupported tokenizer asset")
        _hash(item["sha256"], "tokenizer asset hash")
    _hash(identity["dense_fingerprint"], "dense foundation fingerprint")


def _validate_legacy_reference(reference: object) -> None:
    if not isinstance(reference, dict):
        raise TypeError("Unsupported or malformed legacy_reference")
    variant = reference.get("variant")
    if variant in {"format2-parent", "format3-parent"}:
        expected = {
            "variant",
            "legacy_format",
            "legacy_parent_module_id",
            "legacy_parent_tensor_fingerprint",
        }
        fmt = 2 if variant == "format2-parent" else 3
        if (
            set(reference) != expected
            or type(reference.get("legacy_format")) is not int
            or reference["legacy_format"] != fmt
        ):
            raise ValueError("Unsupported or malformed legacy_reference")
        _identifier(reference["legacy_parent_module_id"], "legacy parent ID")
        _hash(
            reference["legacy_parent_tensor_fingerprint"], "legacy parent fingerprint"
        )
        return
    if variant == "termination-parent-sha256":
        expected = {
            "variant",
            "legacy_format",
            "legacy_parent_module_id",
            "legacy_reference_type",
        }
        if (
            set(reference) != expected
            or reference["legacy_format"] != "bnnms-qwen3-eos-logit-residual-v1"
            or reference["legacy_reference_type"] != "parent_module_sha256"
        ):
            raise ValueError("Malformed termination legacy reference")
        _identifier(reference["legacy_parent_module_id"], "legacy parent ID")
        return
    raise ValueError("Unsupported legacy_reference variant")


def _validate_dependency(dependency: object) -> None:
    if not isinstance(dependency, dict) or set(dependency) != _DEPENDENCY:
        raise ValueError("Malformed format-4 dependency")
    _identifier(dependency["logical_module_id"], "dependency module ID")
    _identifier(dependency["component_id"], "dependency component ID")
    _hash(dependency["component_identity_sha256"], "dependency component identity")
    _hash(dependency["tensor_fingerprint"], "dependency tensor fingerprint")
    if dependency["component_type"] not in {RESIDUAL, EOS}:
        raise ValueError("Unsupported dependency component type")
    if (
        type(dependency["component_type_version"]) is not int
        or dependency["component_type_version"] != 1
    ):
        raise ValueError("Unsupported dependency component version")
    if dependency["reference_kind"] == "execution-aware-v1":
        if dependency["legacy_reference"] is not None:
            raise ValueError("Execution-aware dependency has legacy_reference")
    elif dependency["reference_kind"] == "migrated-legacy-v1":
        _validate_legacy_reference(dependency["legacy_reference"])
    else:
        raise ValueError("Unsupported dependency reference kind")


def _component_spec(
    component: dict, model=None
) -> dict[str, tuple[list[int], torch.dtype]]:
    namespace = component["tensor_namespace"]
    execution = component["execution"]
    if component["component_type"] == RESIDUAL:
        result = {}
        for site in execution["sites"]:
            if model is not None:
                try:
                    projection = model.get_submodule(site["name"])
                except (AttributeError, KeyError) as exc:
                    raise ValueError(
                        f"Unsupported residual attachment site: {site['name']}"
                    ) from exc
                if hasattr(projection, "base"):
                    projection = projection.base
                if (
                    not isinstance(projection, torch.nn.Linear)
                    or projection.in_features != site["in_features"]
                    or projection.out_features != site["out_features"]
                    or str(projection.weight.dtype) != site["projection_dtype"]
                ):
                    raise ValueError(
                        f"Incompatible residual attachment site: {site['name']}"
                    )
            for name, shape in (
                ("U", [site["width"], site["in_features"]]),
                ("V", [site["width"], site["in_features"]]),
                ("D", [site["out_features"], site["width"]]),
            ):
                result[f"{namespace}.{site['name']}.{name}.weight"] = (
                    shape,
                    torch.float32,
                )
        return result
    width = model.lm_head.in_features if model is not None else 1024
    return {
        f"{namespace}.vector": ([width], torch.float32),
        f"{namespace}.bias": ([], torch.float32),
    }


def _site_order(site: dict) -> tuple[int, str]:
    match = re.search(r"\.layers\.(\d+)\.", site["name"])
    return (int(match.group(1)) if match else -1, site["name"])


def _validate_execution(component: dict, model=None) -> None:
    execution = component["execution"]
    if not isinstance(execution, dict):
        raise TypeError("Component execution must be an object")
    if component["component_type"] == RESIDUAL:
        if (
            set(execution) != _EXECUTION_RESIDUAL
            or not isinstance(execution["sites"], list)
            or not execution["sites"]
        ):
            raise ValueError("Malformed residual execution descriptor")
        fixed = {
            "activation": "silu",
            "operation": "D(silu(U(x))*V(x))",
            "parameter_dtype": "torch.float32",
            "input_conversion": "to_parameter_dtype",
            "delta_conversion": "to_projection_output_dtype_before_add",
            "accumulation": "ascending_logical_module_id_then_component_id_sequential_output_dtype_add",
        }
        if any(execution[key] != value for key, value in fixed.items()):
            raise ValueError("Unsupported residual execution contract")
        names = []
        for site in execution["sites"]:
            if not isinstance(site, dict) or set(site) != {
                "name",
                "in_features",
                "out_features",
                "width",
                "projection_dtype",
            }:
                raise ValueError("Malformed residual site descriptor")
            if (
                not isinstance(site["name"], str)
                or not re.fullmatch(
                    r"model\.layers\.(0|[1-9][0-9]*)\.mlp\.down_proj", site["name"]
                )
                or any(
                    type(site[key]) is not int or site[key] <= 0
                    for key in ("in_features", "out_features", "width")
                )
                or site["projection_dtype"] not in {"torch.bfloat16", "torch.float32"}
            ):
                raise ValueError("Invalid residual site dimensions or dtype")
            names.append(site["name"])
        if len(set(names)) != len(names) or execution["sites"] != sorted(
            execution["sites"], key=_site_order
        ):
            raise ValueError("Residual sites are duplicate or not in canonical order")
    elif component["component_type"] == EOS:
        if execution != _EXECUTION_EOS:
            raise ValueError("Unsupported EOS execution descriptor")
        if model is not None and (
            model.lm_head.out_features <= 151645
            or model.config.eos_token_id != 151643
            or model.lm_head.in_features != 1024
        ):
            raise ValueError(
                "Foundation tokenizer/vocabulary is incompatible with EOS target token"
            )
    else:
        raise ValueError("Unsupported component type")


def _validate_qualification(value: object) -> None:
    if value is None:
        return
    fields = {
        "status",
        "training_run",
        "evaluation_reports",
        "qualified_domains",
        "qualified_compositions",
        "known_limitations",
    }
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or value["status"] not in {"experimental", "qualified", "unqualified"}
    ):
        raise ValueError("Malformed format-4 qualification metadata")
    if not isinstance(value["training_run"], str) or any(
        not isinstance(value[key], list)
        or any(not isinstance(item, str) for item in value[key])
        for key in fields - {"status", "training_run"}
    ):
        raise ValueError("Malformed format-4 qualification values")


def _validate_provenance(value: object) -> None:
    if value is None:
        return
    fields = {
        "source_package_path",
        "source_package_sha256",
        "source_format",
        "source_foundation_identity",
        "source_foundation_tensor_fingerprint",
        "validated_portable_foundation_identity_fingerprint",
        "migration_tool",
        "migration_version",
        "component_sources",
        "parent_validations",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("Malformed format-4 migration provenance")
    if (
        not isinstance(value["source_package_path"], str)
        or not Path(value["source_package_path"]).is_absolute()
    ):
        raise ValueError("Malformed source package path provenance")
    for key in (
        "source_package_sha256",
        "validated_portable_foundation_identity_fingerprint",
    ):
        _hash(value[key], key)
    for key in ("migration_tool", "migration_version"):
        if not isinstance(value[key], str):
            raise TypeError("Malformed migration tool provenance")
    source_identity = value["source_foundation_identity"]
    if source_identity is not None:
        if isinstance(source_identity, dict) and "path" in source_identity:
            _validate_legacy_foundation_identity(source_identity)
        else:
            _validate_foundation_identity(source_identity)
    source_fp = value["source_foundation_tensor_fingerprint"]
    if source_fp is not None:
        _hash(source_fp, "source foundation tensor fingerprint")
    if type(value["source_format"]) not in {int, str}:
        raise ValueError("Invalid source format provenance")
    if not isinstance(value["component_sources"], list) or not isinstance(
        value["parent_validations"], list
    ):
        raise TypeError("Invalid migration source lists")
    component_fields = {
        "component_id",
        "source_package_path",
        "source_package_sha256",
        "source_format",
    }
    for row in value["component_sources"]:
        if not isinstance(row, dict) or set(row) != component_fields:
            raise ValueError("Malformed component source record")
        _identifier(row["component_id"], "component source ID")
        if (
            not isinstance(row["source_package_path"], str)
            or not Path(row["source_package_path"]).is_absolute()
        ):
            raise ValueError("Malformed component source path")
        _hash(row["source_package_sha256"], "component source checksum")
        if type(row["source_format"]) not in {int, str}:
            raise ValueError("Malformed component source format")
    parent_fields = {
        "parent_module_id",
        "source_parent_package_path",
        "source_parent_package_sha256",
        "source_parent_format",
        "source_parent_foundation_identity",
        "source_parent_foundation_tensor_fingerprint",
        "source_parent_tensor_fingerprint",
    }
    for row in value["parent_validations"]:
        if not isinstance(row, dict) or set(row) != parent_fields:
            raise ValueError("Malformed parent migration record")
        _identifier(row["parent_module_id"], "parent module ID")
        if (
            not isinstance(row["source_parent_package_path"], str)
            or not Path(row["source_parent_package_path"]).is_absolute()
        ):
            raise ValueError("Malformed parent package path")
        for key in (
            "source_parent_package_sha256",
            "source_parent_foundation_tensor_fingerprint",
            "source_parent_tensor_fingerprint",
        ):
            _hash(row[key], key)
        identity = row["source_parent_foundation_identity"]
        if isinstance(identity, dict) and "path" in identity:
            _validate_legacy_foundation_identity(identity)
        else:
            _validate_foundation_identity(identity)


def _validate_legacy_foundation_identity(identity):
    fields = {"architecture", "model_type", "config", "files", "path"}
    if not isinstance(identity, dict) or set(identity) != fields:
        raise ValueError("Malformed legacy foundation identity")
    if identity["architecture"] != ARCHITECTURE or identity["model_type"] != "qwen3":
        raise ValueError("Unsupported legacy foundation identity")
    if (
        not isinstance(identity["config"], dict)
        or not isinstance(identity["path"], str)
        or not Path(identity["path"]).is_absolute()
    ):
        raise ValueError("Malformed legacy foundation path/config")
    required = {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    if not isinstance(identity["files"], dict) or set(identity["files"]) != required:
        raise ValueError("Malformed legacy foundation file set")
    for value in identity["files"].values():
        _hash(value, "legacy foundation file hash")


@dataclass(frozen=True)
class Format4ComponentCandidate:
    path: Path
    logical_module_id: str
    component_id: str
    component_type: str
    component_type_version: int
    component_identity_sha256: str
    tensor_fingerprint: str
    dependencies: tuple[dict, ...]
    parameter_count: int
    tensor_payload_bytes: int
    qualification_status: str
    status: str = "preliminary_compatible"
    reasons: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            self.logical_module_id,
            self.component_id,
            self.component_identity_sha256,
        )

    @property
    def pair(self) -> tuple[str, str]:
        return (self.logical_module_id, self.component_id)


@dataclass
class LoadedFormat4Component:
    path: Path
    logical_module_id: str
    component: dict
    branches: dict[str, ResidualBranch]
    vector: torch.Tensor | None
    bias: torch.Tensor | None
    qualification_status: str = "unqualified"

    @property
    def component_id(self) -> str:
        return self.component["component_id"]

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            self.logical_module_id,
            self.component_id,
            self.component["component_identity_sha256"],
        )

    @property
    def pair(self) -> tuple[str, str]:
        return (self.logical_module_id, self.component_id)


def _header_spec(sf, metadata: dict, model=None) -> tuple[dict, int, int]:
    names = tuple(sf.keys())
    expected = {}
    count = size = 0
    for component in metadata["components"]:
        spec = _component_spec(component, model)
        expected.update(spec)
        for key, (shape, dtype) in spec.items():
            header = sf.get_slice(key)
            if (
                header.get_shape() != shape
                or _DTYPES.get(header.get_dtype()) is not dtype
            ):
                raise ValueError(f"Format-4 tensor header mismatch: {key}")
            elements = 1
            for dim in shape:
                elements *= dim
            count += elements
            size += elements * torch.empty((), dtype=dtype).element_size()
    if set(names) != set(expected):
        raise ValueError("Format-4 tensor names do not match component schemas")
    return expected, count, size


def _validate_metadata(metadata: dict, expected_tensors: dict) -> None:
    required = _TOP - {"qualification", "provenance"}
    if (
        not isinstance(metadata, dict)
        or not required <= set(metadata)
        or set(metadata) - _TOP
    ):
        raise ValueError("Malformed format-4 metadata fields")
    if (
        type(metadata["format"]) is not int
        or metadata["format"] != FORMAT
        or metadata["kind"] != KIND
        or metadata["architecture"] != ARCHITECTURE
    ):
        raise ValueError("Unsupported format-4 package")
    _identifier(metadata["logical_module_id"], "logical module ID")
    _validate_foundation_identity(metadata["foundation_identity"])
    _hash(
        metadata["foundation_identity_fingerprint"], "foundation identity fingerprint"
    )
    if (
        qwen3_portable_identity_fingerprint(metadata["foundation_identity"])
        != metadata["foundation_identity_fingerprint"]
    ):
        raise ValueError("Portable foundation identity fingerprint mismatch")
    components = metadata["components"]
    if not isinstance(components, list) or not components:
        raise ValueError("Format-4 package must contain components")
    component_ids = []
    for component in components:
        if not isinstance(component, dict) or set(component) != _COMPONENT:
            raise ValueError("Malformed format-4 component fields")
        cid = _identifier(component["component_id"], "component ID")
        component_ids.append(cid)
        typ = component["component_type"]
        if (
            typ not in {RESIDUAL, EOS}
            or type(component["component_type_version"]) is not int
            or component["component_type_version"] != 1
        ):
            raise ValueError("Unsupported format-4 component type/version")
        if component["tensor_namespace"] != f"components.{cid}":
            raise ValueError("Incorrect format-4 tensor namespace")
        _hash(component["tensor_fingerprint"], "component tensor fingerprint")
        _hash(component["component_identity_sha256"], "component identity")
        if not isinstance(component["dependencies"], list):
            raise TypeError("Component dependencies must be an array")
        for dependency in component["dependencies"]:
            _validate_dependency(dependency)
        if component["dependencies"] != sorted(
            component["dependencies"],
            key=lambda d: (
                d["logical_module_id"],
                d["component_id"],
                d["reference_kind"],
            ),
        ):
            raise ValueError("Dependencies are not in canonical order")
        dep_keys = [
            (d["logical_module_id"], d["component_id"])
            for d in component["dependencies"]
        ]
        if (
            len(dep_keys) != len(set(dep_keys))
            or (metadata["logical_module_id"], cid) in dep_keys
        ):
            raise ValueError("Duplicate or self dependency")
        _validate_execution(component)
        if component_identity(component) != component["component_identity_sha256"]:
            raise ValueError(f"Component identity mismatch: {cid}")
    if len(set(component_ids)) != len(component_ids):
        raise ValueError("Duplicate format-4 component ID")
    expected_order = sorted(
        components,
        key=lambda c: (0 if c["component_type"] == RESIDUAL else 1, c["component_id"]),
    )
    if components != expected_order:
        raise ValueError("Format-4 components are not in canonical order")
    if set(expected_tensors) != set(_all_tensor_keys(metadata)):
        raise ValueError("Format-4 tensor namespaces do not match component schemas")
    if (
        executable_module_identity(metadata)
        != metadata["executable_module_identity_sha256"]
    ):
        raise ValueError("Executable module identity mismatch")
    _validate_qualification(metadata.get("qualification"))
    _validate_provenance(metadata.get("provenance"))


def _all_tensor_keys(metadata: dict) -> set[str]:
    keys = set()
    for component in metadata["components"]:
        keys.update(_component_spec(component))
    return keys


def inspect_format4_package(
    path: str | Path, model=None
) -> tuple[dict, tuple[Format4ComponentCandidate, ...]]:
    """Validate package metadata and tensor headers without reading tensor payloads."""
    path = Path(path).expanduser().resolve()
    with safe_open(path, framework="pt", device="cpu") as sf:
        metadata_entries = sf.metadata() or {}
        if (
            set(metadata_entries) != {"bnnms.format", "bnnms.metadata"}
            or metadata_entries["bnnms.format"] != "4"
        ):
            raise ValueError("Unsupported Safetensors metadata for format 4")
        metadata = _strict_json(metadata_entries["bnnms.metadata"])
        if not isinstance(metadata, dict):
            raise TypeError("Format-4 metadata must be a JSON object")
        identity = metadata.get("foundation_identity")
        if model is not None:
            if identity != getattr(model, "_bnnms_portable_foundation_identity", None):
                raise ValueError("Incompatible portable foundation identity")
            if metadata.get("foundation_identity_fingerprint") != getattr(
                model, "_bnnms_portable_foundation_identity_fingerprint", None
            ):
                raise ValueError(
                    "Incompatible portable foundation identity fingerprint"
                )
            if identity.get("dense_fingerprint") != getattr(
                model, "_bnnms_foundation_fingerprint", None
            ):
                raise ValueError("Incompatible dense foundation fingerprint")
        expected = {}
        for component in metadata.get("components", []):
            _validate_execution(component, model)
            expected.update(_component_spec(component, model))
        _validate_metadata(metadata, expected)
        _, _, _ = _header_spec(sf, metadata, model)
        candidates = []
        for component in metadata["components"]:
            spec = _component_spec(component, model)
            parameter_count = sum(
                torch.Size(shape).numel() for shape, _ in spec.values()
            )
            payload = sum(
                torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
                for shape, dtype in spec.values()
            )
            candidates.append(
                Format4ComponentCandidate(
                    path=path,
                    logical_module_id=metadata["logical_module_id"],
                    component_id=component["component_id"],
                    component_type=component["component_type"],
                    component_type_version=component["component_type_version"],
                    component_identity_sha256=component["component_identity_sha256"],
                    tensor_fingerprint=component["tensor_fingerprint"],
                    dependencies=tuple(component["dependencies"]),
                    parameter_count=parameter_count,
                    tensor_payload_bytes=payload,
                    qualification_status=(metadata.get("qualification") or {}).get(
                        "status", "unqualified"
                    ),
                )
            )
        return metadata, tuple(candidates)


def load_format4_component(
    path: str | Path, component_id: str, model, device
) -> LoadedFormat4Component:
    """Read and validate one selected component while leaving sibling tensors unloaded."""
    path = Path(path).expanduser().resolve()
    metadata, _candidates = inspect_format4_package(path, model)
    component = next(
        (
            item
            for item in metadata["components"]
            if item["component_id"] == component_id
        ),
        None,
    )
    if component is None:
        raise ValueError(f"Component {component_id!r} is absent from {path.name}")
    spec = _component_spec(component, model)
    prefix = component["tensor_namespace"] + "."
    with safe_open(path, framework="pt", device="cpu") as sf:
        package_digest = Path(str(path) + ".sha256")
        if package_digest.exists():
            expected = package_digest.read_text(encoding="ascii").split()[0]
            _hash(expected, "external package checksum")
            if _sha(path.read_bytes()) != expected:
                raise ValueError("Format-4 external package checksum mismatch")
        tensors = {key: sf.get_tensor(key) for key in spec}
    if any(
        tensors[key].shape != torch.Size(shape) or tensors[key].dtype is not dtype
        for key, (shape, dtype) in spec.items()
    ):
        raise ValueError("Format-4 component tensor shape/dtype mismatch")
    local = {key.removeprefix(prefix): value for key, value in tensors.items()}
    if tensor_fingerprint(local) != component["tensor_fingerprint"]:
        raise ValueError(
            f"Format-4 component tensor fingerprint mismatch: {component_id}"
        )
    if component_identity(component) != component["component_identity_sha256"]:
        raise ValueError(f"Format-4 component identity mismatch: {component_id}")
    branches = {}
    vector = bias = None
    if component["component_type"] == RESIDUAL:
        for site in component["execution"]["sites"]:
            values = [
                tensors[f"{prefix}{site['name']}.{name}.weight"].to(device=device)
                for name in ("U", "V", "D")
            ]
            branches[site["name"]] = ResidualBranch(*values)
    else:
        vector = tensors[f"{prefix}vector"].to(device=device)
        bias = tensors[f"{prefix}bias"].to(device=device)
    return LoadedFormat4Component(
        path,
        metadata["logical_module_id"],
        component,
        branches,
        vector,
        bias,
        (metadata.get("qualification") or {}).get("status", "unqualified"),
    )


def eos_adjust_logits(
    component: LoadedFormat4Component, hidden: torch.Tensor, logits: torch.Tensor
) -> torch.Tensor:
    if (
        component.component["component_type"] != EOS
        or component.vector is None
        or component.bias is None
    ):
        raise ValueError("Expected a loaded EOS format-4 component")
    adjustment = F.linear(
        hidden.to(dtype=torch.float32),
        component.vector.unsqueeze(0),
        component.bias.reshape(1),
    )
    result = logits.to(dtype=torch.float32).clone()
    result[..., 151645] = result[..., 151645] + adjustment.squeeze(-1)
    return result
