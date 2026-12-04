"""One immutable Qwen3 model and its shared residual-module residency."""

from __future__ import annotations

import copy
import inspect
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from weakref import WeakSet

import torch
from torch import nn

from ..core.qwen3 import load_qwen3_foundation, load_qwen3_tokenizer
from ..modules.qwen3_format4 import (
    EOS as FORMAT4_EOS,
)
from ..modules.qwen3_format4 import (
    RESIDUAL as FORMAT4_RESIDUAL,
)
from ..modules.qwen3_format4 import (
    LoadedFormat4Component,
    active_format4_components,
    eos_adjust_logits,
    format4_execution,
    inspect_format4_package,
)
from ..modules.qwen3_format4 import (
    load_format4_component as read_format4_component,
)
from ..modules.qwen3_residual import (
    LoadedResidualModule,
    Qwen3ResidualDispatcher,
    load_qwen3_residual_module,
    module_execution,
    unwrap_projection,
    validate_module_id,
    wrap_projection,
)


@dataclass(frozen=True)
class ModuleStatus:
    module_id: str
    format: int
    fingerprint: str
    parents: tuple[tuple[str, str], ...]
    targets: tuple[str, ...]
    parameter_count: int
    tensor_payload_bytes: int
    dtype: torch.dtype
    device: torch.device
    active: bool


class Qwen3ModelResidency:
    """Share foundation and module tensors while sessions own all request state."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer=None,
        *,
        close_when_idle=False,
        context_size=None,
    ):
        if getattr(getattr(model, "config", None), "model_type", None) != "qwen3":
            raise ValueError("Expected a Transformers Qwen3ForCausalLM model")
        if not isinstance(getattr(model, "_bnnms_foundation_identity", None), dict):
            raise TypeError("Load the model with load_qwen3_foundation first")
        if not isinstance(getattr(model, "_bnnms_foundation_fingerprint", None), str):
            raise TypeError("Qwen3 foundation fingerprint is missing")
        if getattr(model, "_bnnms_qwen3_residency", None) is not None:
            raise RuntimeError("Qwen3 model already has a resident owner")
        if any(
            parameter.dtype is not torch.bfloat16 for parameter in model.parameters()
        ):
            raise ValueError("Qwen3 foundation parameters must remain bfloat16")
        if tokenizer is not None and not getattr(tokenizer, "chat_template", None):
            raise ValueError("The tokenizer must provide the local Qwen chat template")
        model.requires_grad_(False)
        model.eval()
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        native_context = getattr(model.config, "max_position_embeddings", None)
        if type(native_context) is not int or native_context < 1:
            raise ValueError("Qwen3 model has no valid native context limit")
        if context_size is not None and (
            type(context_size) is not int or not 1 <= context_size <= native_context
        ):
            raise ValueError(
                f"context_size must be between 1 and the native model limit ({native_context})"
            )
        self.context_limit = context_size or native_context
        self.foundation_identity = copy.deepcopy(model._bnnms_foundation_identity)
        self.foundation_fingerprint = model._bnnms_foundation_fingerprint
        self.portable_foundation_identity = copy.deepcopy(
            getattr(model, "_bnnms_portable_foundation_identity", None)
        )
        self.portable_foundation_identity_fingerprint = getattr(
            model, "_bnnms_portable_foundation_identity_fingerprint", None
        )
        self._foundation_parameters = self._dense_parameter_signature()
        self.execution_owner = object()
        self.loaded: dict[str, LoadedResidualModule] = {}
        self.loaded_format4: dict[tuple[str, str, str], LoadedFormat4Component] = {}
        self._sessions = WeakSet()
        self._registry_lock = RLock()
        self.forward_lock = RLock()
        self._close_when_idle = close_when_idle
        self._closed = False
        parameters = inspect.signature(model.forward).parameters
        self.cache_argument = "cache" if "cache" in parameters else "past_key_values"
        self.logits_to_keep_supported = "logits_to_keep" in parameters
        self.per_row_logits_to_keep_supported = "Tensor" in str(
            parameters.get("logits_to_keep", "").annotation
        )
        self._format4_logit_hook = model.lm_head.register_forward_hook(
            self._apply_format4_eos
        )
        model._bnnms_qwen3_residency = self

    @classmethod
    def from_pretrained(
        cls,
        path,
        *,
        device: str | torch.device = "cpu",
        tokenizer: bool = True,
        context_size: int | None = None,
    ) -> Qwen3ModelResidency:
        model = load_qwen3_foundation(path, device=device)
        try:
            local_tokenizer = load_qwen3_tokenizer(path) if tokenizer else None
            return cls(model, local_tokenizer, context_size=context_size)
        except Exception:
            del model
            raise

    def _require_open(self):
        if self._closed or self.model is None:
            raise RuntimeError("Qwen3 model residency is closed")

    def _dense_parameter_signature(self):
        return tuple(
            (
                name.replace(".base.", "."),
                id(parameter),
                parameter.device,
                parameter.dtype,
                parameter._version,
            )
            for name, parameter in self.model.named_parameters()
            if ".branches." not in name and ".component_branches." not in name
        )

    def _apply_format4_eos(self, _module, inputs, output):
        eos_components = [
            component
            for component in active_format4_components(self.execution_owner).values()
            if component.component["component_type"] == FORMAT4_EOS
        ]
        if not eos_components:
            return output
        if len(eos_components) != 1:
            raise RuntimeError("Multiple EOS components reached the Qwen3 logit hook")
        return eos_adjust_logits(eos_components[0], inputs[0], output)

    def verify_foundation(self):
        self._require_open()
        if (
            self.model._bnnms_foundation_identity != self.foundation_identity
            or self.model._bnnms_foundation_fingerprint != self.foundation_fingerprint
            or getattr(self.model, "_bnnms_portable_foundation_identity", None)
            != self.portable_foundation_identity
            or getattr(
                self.model, "_bnnms_portable_foundation_identity_fingerprint", None
            )
            != self.portable_foundation_identity_fingerprint
            or self._dense_parameter_signature() != self._foundation_parameters
        ):
            raise RuntimeError(
                "Frozen Qwen3 foundation changed after residency creation"
            )

    @property
    def session_count(self) -> int:
        with self._registry_lock:
            return len(self._sessions)

    @property
    def active_module_ids(self) -> frozenset[str]:
        with self._registry_lock:
            return frozenset().union(*(session._active for session in self._sessions))

    def create_session(self):
        with self._registry_lock:
            self._require_open()
            from .qwen3_inference import Qwen3InferenceSession

            return Qwen3InferenceSession(self.model, self.tokenizer, residency=self)

    def _register_session(self, session):
        with self._registry_lock:
            self._require_open()
            self._sessions.add(session)

    def _unregister_session(self, session):
        with self._registry_lock:
            self._sessions.discard(session)
            return self._close_when_idle and not self._sessions

    @contextmanager
    def _exclusive_registry(self):
        with self.forward_lock, self._registry_lock:
            self._require_open()
            yield

    def list_loaded_modules(self, *, session=None):
        with self._registry_lock:
            self._require_open()
            active = (
                session._active
                if session is not None
                else set().union(*(item._active for item in self._sessions))
            )
            return tuple(
                ModuleStatus(
                    module_id=module.module_id,
                    format=module.format,
                    fingerprint=module.fingerprint,
                    parents=module.parents,
                    targets=module.targets,
                    parameter_count=module.parameter_count,
                    tensor_payload_bytes=module.tensor_payload_bytes,
                    dtype=module.dtype,
                    device=module.device,
                    active=module_id in active,
                )
                for module_id, module in sorted(self.loaded.items())
            )

    def list_loaded_format4_components(self):
        with self._registry_lock:
            self._require_open()
            return tuple(
                self.loaded_format4[key] for key in sorted(self.loaded_format4)
            )

    def validate_format4_composition(self, components):
        if isinstance(components, dict):
            rows = tuple((*pair, identity) for pair, identity in components.items())
        else:
            rows = tuple(tuple(row) for row in components)
            rows = tuple(
                (*row[0], row[1])
                if len(row) == 2 and isinstance(row[0], tuple)
                else row
                for row in rows
            )
        if len(rows) != len(set(rows)) or any(len(row) != 3 for row in rows):
            raise ValueError("Format-4 composition must contain unique component keys")
        selected = {(row[0], row[1]): row[2] for row in rows}
        if len(selected) != len(rows):
            raise ValueError("A component pair has multiple selected providers")
        loaded = self.loaded_format4
        for pair, identity in selected.items():
            component = loaded.get((*pair, identity))
            if component is None:
                providers = [key for key in loaded if key[:2] == pair]
                if providers:
                    raise ValueError(
                        f"Component provider is ambiguous or incompatible: {pair[0]}/{pair[1]}"
                    )
                raise ValueError(
                    f"Format-4 component is not loaded: {pair[0]}/{pair[1]}"
                )
        eos = [
            item
            for pair, identity in selected.items()
            if (item := loaded[(*pair, identity)]).component["component_type"]
            == FORMAT4_EOS
        ]
        if len(eos) > 1:
            raise ValueError(
                "Only one EOS component may be active; use explicit EOS replacement"
            )
        for pair, identity in selected.items():
            item = loaded[(*pair, identity)]
            for dependency in item.component["dependencies"]:
                dep_pair = (dependency["logical_module_id"], dependency["component_id"])
                dep_identity = selected.get(dep_pair)
                if dep_identity != dependency["component_identity_sha256"]:
                    raise ValueError(
                        f"Component {pair[0]}/{pair[1]} requires exact active dependency "
                        f"{dep_pair[0]}/{dep_pair[1]}"
                    )
                parent = loaded.get((*dep_pair, dep_identity))
                if (
                    parent is None
                    or parent.component["component_type"]
                    != dependency["component_type"]
                    or parent.component["component_type_version"]
                    != dependency["component_type_version"]
                    or parent.component["tensor_fingerprint"]
                    != dependency["tensor_fingerprint"]
                ):
                    raise ValueError(
                        f"Incompatible format-4 dependency {dep_pair[0]}/{dep_pair[1]}"
                    )
        # A dependency cycle is invalid even if every provider is present.
        visiting, visited = set(), set()

        def visit(pair):
            if pair in visiting:
                raise ValueError("Cyclic format-4 component dependency")
            if pair in visited:
                return
            visiting.add(pair)
            item = loaded[(*pair, selected[pair])]
            for dep in item.component["dependencies"]:
                visit((dep["logical_module_id"], dep["component_id"]))
            visiting.remove(pair)
            visited.add(pair)

        for pair in selected:
            visit(pair)
        return selected

    def load_format4_component(self, path, component_id: str):
        with self._exclusive_registry():
            self.verify_foundation()
            _, candidates = inspect_format4_package(path, self.model)
            matches = [item for item in candidates if item.component_id == component_id]
            if len(matches) != 1:
                raise ValueError(
                    f"Component {component_id!r} is missing or ambiguous in package"
                )
            candidate = matches[0]
            key = (
                candidate.logical_module_id,
                candidate.component_id,
                candidate.component_identity_sha256,
            )
            if key in self.loaded_format4:
                return self.loaded_format4[key]
            loaded = read_format4_component(path, component_id, self.model, self.device)
            attached = []
            try:
                if loaded.component["component_type"] == FORMAT4_RESIDUAL:
                    from hashlib import sha256

                    for site, branch in loaded.branches.items():
                        dispatcher = wrap_projection(
                            self.model, site, self.execution_owner
                        )
                        branch_key = sha256(
                            (
                                loaded.logical_module_id
                                + "\0"
                                + loaded.component_id
                                + "\0"
                                + loaded.component["component_identity_sha256"]
                            ).encode("ascii")
                        ).hexdigest()
                        registry_key = (
                            loaded.pair,
                            loaded.component["component_identity_sha256"],
                        )
                        if registry_key in dispatcher._component_branch_keys:
                            continue
                        dispatcher.component_branches[branch_key] = branch
                        dispatcher._component_branch_keys[registry_key] = branch_key
                        attached.append((dispatcher, registry_key, branch_key, site))
                self.loaded_format4[key] = loaded
            except Exception:
                for dispatcher, registry_key, branch_key, site in reversed(attached):
                    del dispatcher.component_branches[branch_key]
                    dispatcher._component_branch_keys.pop(registry_key, None)
                    if not dispatcher.branches and not dispatcher.component_branches:
                        unwrap_projection(self.model, site, self.execution_owner)
                raise
            return loaded

    def unload_format4_component(self, key):
        with self._exclusive_registry():
            loaded = self.loaded_format4.get(tuple(key))
            if loaded is None:
                raise ValueError("Format-4 component is not loaded")
            identity = loaded.component["component_identity_sha256"]
            if any(
                session._active_components.get(loaded.pair) == identity
                for session in self._sessions
            ):
                raise ValueError(
                    "Deactivate the format-4 component in every session before unloading it"
                )
            for session in self._sessions:
                for pair, active_identity in session._active_components.items():
                    dependent = self.loaded_format4.get((*pair, active_identity))
                    if dependent and any(
                        (dep["logical_module_id"], dep["component_id"]) == loaded.pair
                        and dep["component_identity_sha256"] == identity
                        for dep in dependent.component["dependencies"]
                    ):
                        raise ValueError(
                            "Cannot unload a required active format-4 parent"
                        )
            for site in loaded.branches:
                dispatcher = self.model.get_submodule(site)
                registry_key = (loaded.pair, identity)
                branch_key = dispatcher._component_branch_keys.pop(registry_key)
                del dispatcher.component_branches[branch_key]
                if not dispatcher.branches and not dispatcher.component_branches:
                    unwrap_projection(self.model, site, self.execution_owner)
            del self.loaded_format4[loaded.key]

    def _validate_locked(self, module_ids) -> frozenset[str]:
        ids = tuple(module_ids)
        if any(not isinstance(module_id, str) for module_id in ids) or len(
            set(ids)
        ) != len(ids):
            raise ValueError("Composition module IDs must be unique strings")
        selected = frozenset(validate_module_id(module_id) for module_id in ids)
        missing = selected - self.loaded.keys()
        if missing:
            raise ValueError(f"Modules are not loaded: {sorted(missing)}")
        for module_id in selected:
            module = self.loaded[module_id]
            for parent_id, fingerprint in module.parents:
                parent = self.loaded.get(parent_id)
                if (
                    parent is None
                    or parent.fingerprint != fingerprint
                    or parent_id not in selected
                ):
                    raise ValueError(
                        f"Active module {module_id!r} requires exact active parent {parent_id!r}"
                    )
        return selected

    def validate_composition(self, module_ids) -> frozenset[str]:
        with self._registry_lock:
            self._require_open()
            return self._validate_locked(module_ids)

    def set_session_composition(self, session, module_ids):
        with self._registry_lock:
            self._require_open()
            selected = self._validate_locked(module_ids)
            if selected == session._active:
                return False
            session._active = selected
            return True

    def load_module(
        self,
        path,
        *,
        module_id: str | None = None,
        expected_fingerprint: str | None = None,
    ):
        with self._exclusive_registry():
            self.verify_foundation()
            available = {name: item.fingerprint for name, item in self.loaded.items()}
            loaded = load_qwen3_residual_module(
                self.model,
                path,
                module_id=module_id,
                loaded_fingerprints=available,
                owner=self.execution_owner,
            )
            if (
                expected_fingerprint is not None
                and loaded.fingerprint != expected_fingerprint
            ):
                raise ValueError("Loaded module fingerprint differs from registry")
            if loaded.module_id in self.loaded:
                raise ValueError(f"Module ID is already loaded: {loaded.module_id}")
            dispatchers = {}
            newly_wrapped = []
            try:
                for site, branch in loaded.branches.items():
                    existing = self.model.get_submodule(site)
                    if (
                        isinstance(existing, Qwen3ResidualDispatcher)
                        and existing._owner is not self.execution_owner
                    ):
                        raise RuntimeError("Qwen3 projection has a different owner")
                    dispatcher = wrap_projection(self.model, site, self.execution_owner)
                    dispatchers[site] = dispatcher
                    if not dispatcher.branches and not dispatcher.component_branches:
                        newly_wrapped.append(site)
                    dispatcher.branches[loaded.module_id] = branch
            except Exception:
                for site, dispatcher in dispatchers.items():
                    if loaded.module_id in dispatcher.branches:
                        del dispatcher.branches[loaded.module_id]
                for site in reversed(newly_wrapped):
                    dispatcher = self.model.get_submodule(site)
                    if not dispatcher.branches and not dispatcher.component_branches:
                        unwrap_projection(self.model, site, self.execution_owner)
                raise
            self.loaded[loaded.module_id] = loaded
            return loaded

    def unload_module(self, module_id: str):
        with self._exclusive_registry():
            validate_module_id(module_id)
            module = self.loaded.get(module_id)
            if module is None:
                raise ValueError(f"Module is not loaded: {module_id}")
            if any(module_id in session._active for session in self._sessions):
                raise ValueError(
                    "Deactivate the module in every session before unloading it"
                )
            dependents = [
                item.module_id
                for item in self.loaded.values()
                if any(parent_id == module_id for parent_id, _ in item.parents)
            ]
            if dependents:
                raise ValueError(
                    f"Cannot unload a required parent; loaded dependents: {sorted(dependents)}"
                )
            for site in module.targets:
                dispatcher = self.model.get_submodule(site)
                del dispatcher.branches[module_id]
            del self.loaded[module_id]
            for site in module.targets:
                dispatcher = self.model.get_submodule(site)
                if (
                    isinstance(dispatcher, Qwen3ResidualDispatcher)
                    and not dispatcher.branches
                    and not dispatcher.component_branches
                ):
                    unwrap_projection(self.model, site, self.execution_owner)

    def forward(
        self,
        session,
        input_ids,
        *,
        cache=None,
        use_cache: bool,
        logits_to_keep=0,
        attention_mask=None,
        position_ids=None,
    ):
        with self.forward_lock:
            self.verify_foundation()
            model = self.model
            kwargs = {"input_ids": input_ids, "use_cache": use_cache}
            if self.logits_to_keep_supported:
                kwargs["logits_to_keep"] = logits_to_keep
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            if cache is not None:
                kwargs[self.cache_argument] = cache
                seen = len(session._cache_tokens)
                if attention_mask is None:
                    kwargs["attention_mask"] = torch.ones(
                        (input_ids.shape[0], seen + input_ids.shape[1]),
                        dtype=torch.long,
                        device=input_ids.device,
                    )
            with (
                module_execution(
                    self.execution_owner, session._active, session._active_components
                ),
                format4_execution(
                    self.execution_owner,
                    {
                        pair: self.loaded_format4[(*pair, identity)]
                        for pair, identity in session._active_components.items()
                    },
                ),
                torch.inference_mode(),
            ):
                output = model(**kwargs)
        logits = output.logits
        new_cache = None
        if use_cache:
            new_cache = getattr(output, "cache", None)
            if new_cache is None:
                new_cache = getattr(output, "past_key_values", None)
            if new_cache is None:
                raise RuntimeError("Transformers Qwen3 did not return a KV cache")
        return logits, new_cache

    def close(self):
        with self._exclusive_registry():
            if self._sessions:
                raise RuntimeError("Cannot close Qwen3 residency while sessions remain")
            model = self.model
            for module in self.loaded.values():
                for site in module.targets:
                    dispatcher = model.get_submodule(site)
                    del dispatcher.branches[module.module_id]
            self.loaded.clear()
            for loaded in tuple(self.loaded_format4.values()):
                for site in loaded.branches:
                    dispatcher = model.get_submodule(site)
                    key = (loaded.pair, loaded.component["component_identity_sha256"])
                    branch_key = dispatcher._component_branch_keys.pop(key)
                    del dispatcher.component_branches[branch_key]
            self.loaded_format4.clear()
            self._format4_logit_hook.remove()
            for site, module in tuple(model.named_modules()):
                if isinstance(module, Qwen3ResidualDispatcher):
                    if module.branches or module.component_branches:
                        raise RuntimeError(
                            "Cannot close with residual branches registered"
                        )
                    unwrap_projection(model, site, self.execution_owner)
            model._bnnms_qwen3_residency = None
            self.model = None
            self.tokenizer = None
            self._closed = True
