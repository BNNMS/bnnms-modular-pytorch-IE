"""Training-compatible residual SwiGLU loading and Qwen3 projection dispatch."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from ..core.qwen3 import (
    ARCHITECTURE,
    qwen3_state_fingerprint,
    qwen3_tensor_spec,
)

_MODULE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_SITE = re.compile(r"model\.layers\.(0|[1-9][0-9]*)\.mlp\.down_proj\Z")
_EXECUTION: ContextVar[
    tuple[object, frozenset[str], dict[tuple[str, str], str]] | None
] = ContextVar("qwen3_module_execution", default=None)


def validate_module_id(module_id: str) -> str:
    if not isinstance(module_id, str) or not _MODULE_ID.fullmatch(module_id):
        raise ValueError("Invalid residual module identifier")
    return module_id


@contextmanager
def module_execution(
    owner: object,
    active_ids: frozenset[str],
    active_components: dict[tuple[str, str], str] | None = None,
):
    token = _EXECUTION.set((owner, active_ids, active_components or {}))
    try:
        yield
    finally:
        _EXECUTION.reset(token)


class ResidualBranch(nn.Module):
    """An immutable U/V/D branch with the reference's operation order."""

    def __init__(self, u: Tensor, v: Tensor, d: Tensor):
        super().__init__()
        self.U = nn.Parameter(u.detach().clone())
        self.V = nn.Parameter(v.detach().clone())
        self.D = nn.Parameter(d.detach().clone())
        self.requires_grad_(False)
        self.eval()

    def forward(self, inputs: Tensor) -> Tensor:
        module_input = inputs.to(dtype=self.U.dtype)
        return F.linear(
            F.silu(F.linear(module_input, self.U)) * F.linear(module_input, self.V),
            self.D,
        )


class Qwen3ResidualDispatcher(nn.Module):
    """Preserve one dense projection and add its active branches in ID order."""

    _bnnms_qwen3_dispatcher = True

    def __init__(self, base: nn.Linear, owner: object):
        super().__init__()
        self.base = base
        self.branches = nn.ModuleDict()
        self.component_branches = nn.ModuleDict()
        self._component_branch_keys = {}
        self._owner = owner
        self.eval()

    def forward(self, inputs: Tensor) -> Tensor:
        result = self.base(inputs)
        execution = _EXECUTION.get()
        if execution is None or execution[0] is not self._owner:
            raise RuntimeError(
                "Run a wrapped Qwen3 model through its owning inference session"
            )
        active_components = execution[2] if len(execution) > 2 else {}
        branch_rows = [
            (module_id, module_id, self.branches[module_id])
            for module_id in execution[1].intersection(self.branches.keys())
        ]
        for pair, identity in active_components.items():
            branch_key = self._component_branch_keys.get((pair, identity))
            if branch_key is not None and branch_key in self.component_branches:
                branch_rows.append(
                    (pair[0], pair[1], self.component_branches[branch_key])
                )
        for _, _, branch in sorted(branch_rows, key=lambda row: (row[0], row[1])):
            delta = branch(inputs).to(dtype=result.dtype)
            result = result + delta
        return result


@dataclass(frozen=True)
class LoadedResidualModule:
    module_id: str
    path: Path
    format: int
    parents: tuple[tuple[str, str], ...]
    targets: tuple[str, ...]
    branches: dict[str, ResidualBranch]
    fingerprint: str
    parameter_count: int
    tensor_payload_bytes: int
    dtype: torch.dtype
    device: torch.device


def _dense_projection(model, site: str) -> nn.Linear:
    match = _SITE.fullmatch(site)
    if match is None or int(match.group(1)) >= model.config.num_hidden_layers:
        raise ValueError(f"Unsupported Qwen3 residual site: {site}")
    layer = model.get_submodule(site)
    if isinstance(layer, Qwen3ResidualDispatcher):
        layer = layer.base
    if not isinstance(layer, nn.Linear):
        raise ValueError(f"Unsupported Qwen3 residual site: {site}")  # noqa: TRY004
    return layer


def _expected_spec(model, targets, width: int, dtype: torch.dtype) -> dict:
    result = {}
    for site in targets:
        base = _dense_projection(model, site)
        for key, shape in (
            ("U", [width, base.in_features]),
            ("V", [width, base.in_features]),
            ("D", [base.out_features, width]),
        ):
            result[f"{site}.{key}.weight"] = [shape, str(dtype)]
    return result


def _read_checkpoint(path: str | Path):
    path = Path(path)
    with safe_open(path, framework="pt", device="cpu") as sf:
        raw = (sf.metadata() or {}).get("checkpoint")
        if not isinstance(raw, str):
            raise ValueError("Missing Qwen module checkpoint metadata")  # noqa: TRY004
        try:
            info = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Malformed Qwen module checkpoint metadata") from exc
        if not isinstance(info, dict):
            raise ValueError("Malformed Qwen module checkpoint metadata")  # noqa: TRY004
        names = tuple(sf.keys())
        state = {name: sf.get_tensor(name) for name in names}
    return path.resolve(), info, state


def load_qwen3_residual_module(
    model,
    path: str | Path,
    *,
    module_id: str | None = None,
    loaded_fingerprints: dict[str, str] | None = None,
    owner: object,
) -> LoadedResidualModule:
    """Validate a training v1/v2/v3 residual before constructing branches."""
    foundation_identity = getattr(model, "_bnnms_foundation_identity", None)
    foundation_fingerprint = getattr(model, "_bnnms_foundation_fingerprint", None)
    if not isinstance(foundation_identity, dict) or not isinstance(
        foundation_fingerprint, str
    ):
        raise ValueError("Use load_qwen3_foundation before loading residual modules")  # noqa: TRY004

    path, info, state = _read_checkpoint(path)
    fmt = info.get("format")
    if type(fmt) is not int:
        raise ValueError(f"Unsupported Qwen module format: {fmt!r}")
    common = {
        "format",
        "kind",
        "architecture",
        "foundation",
        "foundation_fingerprint",
        "module_config",
        "tensors",
    }
    if fmt == 1:
        if set(info) != common or info.get("kind") != "residual-swiglu":
            raise ValueError("Unsupported or malformed Qwen format-1 module")
        if module_id is None:
            raise ValueError("Legacy residual checkpoints require a runtime module ID")
        runtime_id = validate_module_id(module_id)
        parents: tuple[tuple[str, str], ...] = ()
    elif fmt in (2, 3):
        expected_fields = common | {"module_id", "parents"}
        if fmt == 3:
            expected_fields |= {"foundation_identity_fingerprint"}
        if set(info) != expected_fields or info.get("kind") != "residual-swiglu-named":
            raise ValueError(f"Unsupported or malformed Qwen format-{fmt} module")
        embedded_id = validate_module_id(info.get("module_id"))
        if module_id is not None and module_id != embedded_id:
            raise ValueError("Named checkpoint module ID cannot be overridden")
        runtime_id = embedded_id
        raw_parents = info.get("parents")
        if not isinstance(raw_parents, list):
            raise ValueError("Invalid named residual parent metadata")
        seen = set()
        parsed = []
        available = loaded_fingerprints or {}
        for parent in raw_parents:
            if not isinstance(parent, dict) or set(parent) != {
                "module_id",
                "fingerprint",
            }:
                raise ValueError("Invalid required parent record")
            parent_id = validate_module_id(parent["module_id"])
            fingerprint = parent["fingerprint"]
            if (
                parent_id in seen
                or parent_id == runtime_id
                or not isinstance(fingerprint, str)
            ):
                raise ValueError("Duplicate or invalid required parent")
            if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
                raise ValueError("Invalid required parent fingerprint")
            if available.get(parent_id) != fingerprint:
                raise ValueError(
                    f"Missing or incompatible required parent module: {parent_id}"
                )
            seen.add(parent_id)
            parsed.append((parent_id, fingerprint))
        parents = tuple(parsed)
    else:
        raise ValueError(f"Unsupported Qwen module format: {fmt!r}")

    if info.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported Qwen module architecture")
    if fmt == 3:
        portable_identity = getattr(model, "_bnnms_portable_foundation_identity", None)
        portable_fingerprint = getattr(
            model, "_bnnms_portable_foundation_identity_fingerprint", None
        )
        embedded_identity = info.get("foundation")
        identity_fingerprint = info.get("foundation_identity_fingerprint")
        if (
            not isinstance(portable_identity, dict)
            or embedded_identity != portable_identity
            or not isinstance(identity_fingerprint, str)
            or not re.fullmatch(r"[0-9a-f]{64}", identity_fingerprint)
            or identity_fingerprint != portable_fingerprint
        ):
            raise ValueError("Incompatible portable Qwen foundation identity")
    elif info.get("foundation") != foundation_identity:
        raise ValueError("Incompatible Qwen foundation identity")
    if info.get("foundation_fingerprint") != foundation_fingerprint:
        raise ValueError("Incompatible Qwen foundation fingerprint")

    config = info.get("module_config")
    if not isinstance(config, dict) or set(config) != {
        "targets",
        "hidden_width",
        "dtype",
        "sites",
    }:
        raise ValueError("Invalid Qwen residual module configuration")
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
        raise ValueError("Invalid Qwen residual module configuration")
    dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("Unsupported Qwen residual parameter dtype")

    expected = _expected_spec(model, targets, width, dtype)
    if (
        any(tensor.layout is not torch.strided for tensor in state.values())
        or info.get("tensors") != expected
        or qwen3_tensor_spec(state) != expected
    ):
        raise ValueError("Incompatible Qwen residual tensor names, shapes, or dtypes")
    modules = dict(model.named_modules())
    for site in targets:
        base = _dense_projection(model, site)
        expected_site = {
            "in_features": base.in_features,
            "out_features": base.out_features,
            "base_dtype": str(base.weight.dtype),
        }
        if sites[site] != expected_site:
            raise ValueError(f"Incompatible Qwen residual attachment site: {site}")
        existing = modules.get(site)
        if existing is not None and not isinstance(
            existing, (nn.Linear, Qwen3ResidualDispatcher)
        ):
            raise ValueError(f"Incompatible Qwen residual attachment site: {site}")

    branches = {}
    for site in targets:
        branch = ResidualBranch(
            state[f"{site}.U.weight"],
            state[f"{site}.V.weight"],
            state[f"{site}.D.weight"],
        ).to(device=next(model.parameters()).device)
        branches[site] = branch
    branch_state = {
        f"{site}.{key}.weight": state[f"{site}.{key}.weight"]
        for site in targets
        for key in ("U", "V", "D")
    }
    parameter_count = sum(tensor.numel() for tensor in state.values())
    payload_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in state.values()
    )
    return LoadedResidualModule(
        module_id=runtime_id,
        path=path,
        format=fmt,
        parents=parents,
        targets=tuple(targets),
        branches=branches,
        fingerprint=qwen3_state_fingerprint(branch_state),
        parameter_count=parameter_count,
        tensor_payload_bytes=payload_bytes,
        dtype=dtype,
        device=next(model.parameters()).device,
    )


def wrap_projection(model, site: str, owner: object) -> Qwen3ResidualDispatcher:
    layer = model.get_submodule(site)
    if isinstance(layer, Qwen3ResidualDispatcher):
        if layer._owner is not owner:
            raise RuntimeError(
                "Qwen3 projection is owned by a different inference session"
            )
        return layer
    if not isinstance(layer, nn.Linear):
        raise ValueError(f"Unsupported Qwen3 residual site: {site}")  # noqa: TRY004
    parent, _, child = site.rpartition(".")
    dispatcher = Qwen3ResidualDispatcher(layer, owner)
    dispatcher.train(False)
    setattr(model.get_submodule(parent), child, dispatcher)
    return dispatcher


def unwrap_projection(model, site: str, owner: object) -> None:
    layer = model.get_submodule(site)
    if not isinstance(layer, Qwen3ResidualDispatcher) or layer._owner is not owner:
        raise RuntimeError(f"Qwen3 projection is not owned by this session: {site}")
    if layer.branches or layer.component_branches:
        raise RuntimeError("Cannot unwrap a projection with loaded residual modules")
    parent, _, child = site.rpartition(".")
    setattr(model.get_submodule(parent), child, layer.base)
