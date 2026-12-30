"""OpenAI-compatible subset over one serialized Qwen3 inference session."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import sys
import threading
import time
import tomllib
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


@dataclass(frozen=True)
class VirtualModel:
    model_id: str
    modules: tuple[str, ...] = ()
    qualification_status: str = "mechanical_interoperability_only"
    built_in: bool = True
    components: tuple[str, ...] = ()


@dataclass(frozen=True)
class Qwen3ServingConfig:
    foundation_path: Path
    modules: dict[str, Path]
    models: tuple[VirtualModel, ...]
    device: str = "cpu"
    use_cache: bool = False
    max_generation_tokens: int = 512
    context_size: int | None = None
    max_request_bytes: int = 1_048_576
    queue_capacity: int = 4
    max_active_sessions: int = 2
    max_aggregate_context_tokens: int = 8192
    stream_buffer_tokens: int = 8
    stream_backpressure_timeout_seconds: float = 30.0
    api_key: str | None = None
    admin_api_key: str | None = None
    module_qualification: dict[str, str] = field(default_factory=dict)
    foundation_model_id: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    default_temperature: float = 1.0
    default_top_p: float = 1.0
    max_batch_size: int = 1
    max_batch_token_positions: int = 8192
    max_batch_padding_fraction: float = 0.5
    max_batch_cache_token_positions: int = 32768
    max_batch_cache_padding_fraction: float = 0.5
    max_batch_cache_staging_bytes: int = 1073741824
    enable_variable_length_cached_batching: bool = False
    discover_modules: bool = False
    selected_modules: tuple[str, ...] = ()
    startup_model_id: str = "qwen3-selected"
    legacy_module_ids: dict[str, str] = field(default_factory=dict)
    resolved_modules: dict[str, str] = field(default_factory=dict)
    module_ask: bool = False
    component_paths: dict[str, Path] = field(default_factory=dict)
    selected_components: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.use_cache) is not bool:
            raise ValueError("use_cache must be a boolean")
        if type(self.enable_variable_length_cached_batching) is not bool:
            raise ValueError("enable_variable_length_cached_batching must be a boolean")
        if type(self.discover_modules) is not bool or type(self.module_ask) is not bool:
            raise ValueError("Module discovery flags must be booleans")
        if (
            self.selected_modules or self.selected_components
        ) and not self.discover_modules:
            raise ValueError("selected module/component lists require discover_modules")
        if len(set(self.selected_modules)) != len(self.selected_modules):
            raise ValueError("selected_modules must be unique")
        if len(set(self.selected_components)) != len(self.selected_components):
            raise ValueError("selected_components must be unique")
        if set(self.selected_components) - self.component_paths.keys():
            raise ValueError(
                "Every selected component must have a trusted registered path"
            )
        if not isinstance(self.startup_model_id, str) or not self.startup_model_id:
            raise ValueError("startup_model_id must be a nonempty string")
        if (
            self.legacy_module_ids or self.resolved_modules or self.module_ask
        ) and not self.discover_modules:
            raise ValueError(
                "Legacy mappings, duplicate resolutions, and module_ask require discovery"
            )
        if (
            type(self.max_generation_tokens) is not int
            or self.max_generation_tokens < 1
        ):
            raise ValueError("max_generation_tokens must be positive")
        if self.context_size is not None and (
            type(self.context_size) is not int or self.context_size < 1
        ):
            raise ValueError("context_size must be a positive integer")
        if (
            type(self.max_request_bytes) is not int
            or type(self.queue_capacity) is not int
            or self.max_request_bytes < 1
            or self.queue_capacity < 1
        ):
            raise ValueError("Request size and queue capacity must be positive")
        if (
            type(self.max_active_sessions) is not int
            or self.max_active_sessions < 1
            or type(self.max_batch_size) is not int
            or not 1 <= self.max_batch_size <= self.max_active_sessions
            or type(self.max_batch_token_positions) is not int
            or self.max_batch_token_positions < 1
            or type(self.max_batch_cache_token_positions) is not int
            or self.max_batch_cache_token_positions < 1
            or type(self.max_batch_cache_staging_bytes) is not int
            or self.max_batch_cache_staging_bytes < 1
            or type(self.max_aggregate_context_tokens) is not int
            or self.max_aggregate_context_tokens < 1
            or type(self.stream_buffer_tokens) is not int
            or self.stream_buffer_tokens < 1
        ):
            raise ValueError("Session and aggregate token limits must be positive")
        if (
            isinstance(self.max_batch_padding_fraction, bool)
            or not isinstance(self.max_batch_padding_fraction, (int, float))
            or not math.isfinite(self.max_batch_padding_fraction)
            or not 0 <= self.max_batch_padding_fraction <= 1
        ):
            raise ValueError("max_batch_padding_fraction must be between 0 and 1")
        if (
            isinstance(self.max_batch_cache_padding_fraction, bool)
            or not isinstance(self.max_batch_cache_padding_fraction, (int, float))
            or not math.isfinite(self.max_batch_cache_padding_fraction)
            or not 0 <= self.max_batch_cache_padding_fraction <= 1
        ):
            raise ValueError("max_batch_cache_padding_fraction must be between 0 and 1")
        if (
            isinstance(self.stream_backpressure_timeout_seconds, bool)
            or not isinstance(self.stream_backpressure_timeout_seconds, (int, float))
            or not math.isfinite(self.stream_backpressure_timeout_seconds)
            or self.stream_backpressure_timeout_seconds <= 0
        ):
            raise ValueError("Stream backpressure timeout must be positive")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if (
            isinstance(self.default_temperature, bool)
            or not isinstance(self.default_temperature, (int, float))
            or not math.isfinite(self.default_temperature)
            or not 0 <= self.default_temperature <= 2
        ):
            raise ValueError("default_temperature must be between 0 and 2")
        if (
            isinstance(self.default_top_p, bool)
            or not isinstance(self.default_top_p, (int, float))
            or not math.isfinite(self.default_top_p)
            or not 0 < self.default_top_p <= 1
        ):
            raise ValueError("default_top_p must be in (0, 1]")
        if len({model.model_id for model in self.models}) != len(self.models):
            raise ValueError("Virtual model IDs must be unique")
        if not self.models:
            raise ValueError("At least one virtual model must be registered")
        if any(
            not model.model_id or not isinstance(model.qualification_status, str)
            for model in self.models
        ):
            raise ValueError("Virtual models need a nonempty ID and string status")
        if len(self.modules) != len(set(self.modules)):
            raise ValueError("Module IDs must be unique")
        for model in self.models:
            if len(set(model.modules)) != len(model.modules):
                raise ValueError(
                    f"Duplicate module in composition for {model.model_id}"
                )
            missing = set(model.modules) - self.modules.keys()
            if missing:
                raise ValueError(
                    f"Unregistered modules in {model.model_id}: {sorted(missing)}"
                )
            if len(set(model.components)) != len(model.components):
                raise ValueError(
                    f"Duplicate component in composition for {model.model_id}"
                )
            unknown_components = set(model.components) - self.component_paths.keys()
            if unknown_components:
                raise ValueError(
                    f"Unregistered components in {model.model_id}: {sorted(unknown_components)}"
                )
        if (
            self.api_key
            and self.admin_api_key
            and hmac.compare_digest(self.api_key, self.admin_api_key)
        ):
            raise ValueError("Inference and administrator credentials must differ")
        if set(self.module_qualification) - self.modules.keys():
            raise ValueError("Module qualification metadata references unknown IDs")
        base_ids = [
            model.model_id
            for model in self.models
            if not model.modules and not model.components
        ]
        if self.foundation_model_id is None:
            if len(base_ids) != 1:
                raise ValueError("Configure the unique foundation-only model ID")
            object.__setattr__(self, "foundation_model_id", base_ids[0])
        elif self.foundation_model_id not in base_ids:
            raise ValueError("foundation_model_id must name a foundation-only model")


@dataclass
class _Job:
    request_id: str
    model: VirtualModel
    mode: str
    input_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    stop: tuple[str, ...]
    stream: bool
    include_usage: bool
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)
    started: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Future | None = None
    reserved_modules: tuple[str, ...] = ()
    session: object | None = None
    text_stream: object | None = None
    generated_ids: list[int] = field(default_factory=list)
    generation_started: bool = False
    prefill_pending: bool = False
    output_slots: threading.BoundedSemaphore | None = None
    result: dict | None = None
    reserved_tokens: int = 0
    residency_session_id: str | None = None
    backpressure_since: float | None = None


@dataclass
class _ManagementJob:
    action: str
    payload: dict
    loop: asyncio.AbstractEventLoop
    done: asyncio.Future
    cancel: threading.Event = field(default_factory=threading.Event)
    started: asyncio.Event = field(default_factory=asyncio.Event)


class APIError(Exception):
    def __init__(self, status: int, message: str, *, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


def _within_batch_limits(
    config: Qwen3ServingConfig, key: tuple, lengths: list[int]
) -> bool:
    if len(lengths) < 2:
        return True
    if (
        len(key) > 9
        and key[8]
        and len(set(lengths)) > 1
        and not config.enable_variable_length_cached_batching
    ):
        return False
    positions = len(lengths) * max(lengths)
    padding_fraction = 1 - sum(lengths) / positions
    if len(key) > 9 and key[8] and key[9] == "decode":
        token_bytes = key[13]
        staged_bytes = token_bytes * (
            2 * len(lengths) * max(lengths)
            + len(lengths) * (max(lengths) + 1)
            + sum(length + 1 for length in lengths)
            + 2 * max(length + 1 for length in lengths)
        )
        return (
            positions <= config.max_batch_cache_token_positions
            and padding_fraction <= config.max_batch_cache_padding_fraction
            and staged_bytes <= config.max_batch_cache_staging_bytes
        )
    return (
        positions <= config.max_batch_token_positions
        and padding_fraction <= config.max_batch_padding_fraction
    )


def load_config(path: str | Path) -> Qwen3ServingConfig:
    config_path = Path(path).expanduser().resolve()
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    server = raw.get("server", {})
    if not isinstance(server, dict):
        raise TypeError("[server] must be a TOML table")
    discovery = raw.get("discovery", {})
    if not isinstance(discovery, dict):
        raise TypeError("[discovery] must be a TOML table")

    def resolve(value: str) -> Path:
        path_value = Path(value).expanduser()
        return (
            (config_path.parent / path_value).resolve()
            if not path_value.is_absolute()
            else path_value
        )

    module_rows = raw.get("modules", [])
    component_rows = raw.get("components", [])
    model_rows = raw.get("models", [])
    if not all(
        isinstance(value, list) for value in (module_rows, component_rows, model_rows)
    ):
        raise TypeError("modules, components and models must be arrays of TOML tables")
    module_paths = {}
    for row in module_rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not isinstance(row.get("path"), str)
            or row["id"] in module_paths
        ):
            raise ValueError("Each module needs a unique string id and path")
        module_paths[row["id"]] = resolve(row["path"])
    component_paths = {}
    for row in component_rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not isinstance(row.get("path"), str)
            or row["id"] in component_paths
        ):
            raise ValueError(
                "Each component needs a unique LOGICAL/COMPONENT id and path"
            )
        component_paths[row["id"]] = resolve(row["path"])
    models = []
    for row in model_rows:
        module_ids = row.get("modules", []) if isinstance(row, dict) else None
        component_ids = row.get("components", []) if isinstance(row, dict) else None
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not isinstance(module_ids, list)
            or any(not isinstance(module_id, str) for module_id in module_ids)
            or not isinstance(component_ids, list)
            or any(not isinstance(component_id, str) for component_id in component_ids)
        ):
            raise ValueError("Each model needs a string id and string module ID list")
        models.append(
            VirtualModel(
                model_id=row["id"],
                modules=tuple(module_ids),
                qualification_status=row.get(
                    "qualification_status", "mechanical_interoperability_only"
                ),
                built_in=True,
                components=tuple(component_ids),
            )
        )
    key_env = server.get("api_key_env")
    if key_env is not None and not isinstance(key_env, str):
        raise ValueError("api_key_env must be a string")
    api_key = os.environ.get(key_env) if key_env else None
    admin_key_env = server.get("admin_api_key_env")
    if admin_key_env is not None and not isinstance(admin_key_env, str):
        raise ValueError("admin_api_key_env must be a string")
    admin_api_key = os.environ.get(admin_key_env) if admin_key_env else None
    qualifications = {}
    for row in module_rows:
        status = row.get("qualification_status", "mechanical_interoperability_only")
        if not isinstance(status, str) or not status:
            raise ValueError("module qualification_status must be a nonempty string")
        qualifications[row["id"]] = status
    foundation = server.get("foundation")
    if not isinstance(foundation, str):
        raise TypeError("[server].foundation must be a path string")
    discovery_enabled = discovery.get("enabled", False)
    if type(discovery_enabled) is not bool:
        raise ValueError("[discovery].enabled must be a boolean")
    selected_modules = discovery.get("selected_modules", [])
    selected_components = discovery.get("selected_components", [])
    legacy_module_ids = discovery.get("legacy_module_ids", {})
    resolved_modules = discovery.get("resolved_modules", {})
    if not isinstance(selected_modules, list) or any(
        not isinstance(item, str) for item in selected_modules
    ):
        raise ValueError("[discovery].selected_modules must be an array of IDs")
    if not isinstance(selected_components, list) or any(
        not isinstance(item, str) for item in selected_components
    ):
        raise ValueError(
            "[discovery].selected_components must be an array of selectors"
        )
    if not isinstance(legacy_module_ids, dict) or any(
        not isinstance(path_value, str) or not isinstance(module_id, str)
        for path_value, module_id in legacy_module_ids.items()
    ):
        raise ValueError("[discovery].legacy_module_ids must map paths to IDs")
    if not isinstance(resolved_modules, dict) or any(
        not isinstance(module_id, str) or not isinstance(path_value, str)
        for module_id, path_value in resolved_modules.items()
    ):
        raise ValueError("[discovery].resolved_modules must map IDs to paths")
    discovery_enabled = bool(
        discovery_enabled
        or selected_modules
        or selected_components
        or legacy_module_ids
        or resolved_modules
    )
    return Qwen3ServingConfig(
        foundation_path=resolve(foundation),
        modules=module_paths,
        models=tuple(models),
        device=server.get("device", "cpu"),
        use_cache=server.get("use_cache", False),
        max_generation_tokens=server.get("max_generation_tokens", 512),
        context_size=server.get("context_size"),
        max_request_bytes=server.get("max_request_bytes", 1_048_576),
        queue_capacity=server.get("queue_capacity", 4),
        max_active_sessions=server.get("max_active_sessions", 2),
        max_batch_size=server.get("max_batch_size", 1),
        max_batch_token_positions=server.get("max_batch_token_positions", 8192),
        max_batch_padding_fraction=server.get("max_batch_padding_fraction", 0.5),
        max_batch_cache_token_positions=server.get(
            "max_batch_cache_token_positions", 32768
        ),
        max_batch_cache_padding_fraction=server.get(
            "max_batch_cache_padding_fraction", 0.5
        ),
        max_batch_cache_staging_bytes=server.get(
            "max_batch_cache_staging_bytes", 1073741824
        ),
        enable_variable_length_cached_batching=server.get(
            "enable_variable_length_cached_batching", False
        ),
        max_aggregate_context_tokens=server.get("max_aggregate_context_tokens", 8192),
        stream_buffer_tokens=server.get("stream_buffer_tokens", 8),
        stream_backpressure_timeout_seconds=server.get(
            "stream_backpressure_timeout_seconds", 30.0
        ),
        api_key=api_key,
        admin_api_key=admin_api_key,
        module_qualification=qualifications,
        foundation_model_id=server.get("foundation_model_id"),
        host=server.get("host", "127.0.0.1"),
        port=server.get("port", 8000),
        discover_modules=discovery_enabled,
        selected_modules=tuple(selected_modules),
        startup_model_id=discovery.get("startup_model_id", "qwen3-selected"),
        legacy_module_ids=legacy_module_ids,
        resolved_modules=resolved_modules,
        component_paths=component_paths,
        selected_components=tuple(selected_components),
    )


def load_server(config: Qwen3ServingConfig):
    """Load one foundation and only the explicitly registered/selected modules."""
    from ..modules.qwen3_discovery import (
        SelectionCancelled,
        discover_qwen3_modules,
        select_modules_interactively,
        validate_discovered_selection,
    )
    from ..runtime.qwen3_inference import Qwen3InferenceSession

    session = Qwen3InferenceSession.from_pretrained(
        config.foundation_path,
        device=config.device,
        context_size=config.context_size,
    )
    try:
        for module_id, path in config.modules.items():
            session.load_module(path, module_id=module_id)
        component_paths = dict(config.component_paths)
        for selector, path in component_paths.items():
            logical_id, slash, component_id = selector.partition("/")
            if not slash or not logical_id or not component_id:
                raise ValueError(f"Invalid format-4 component selector: {selector}")
            loaded = session._residency.load_format4_component(path, component_id)
            if loaded.pair != (logical_id, component_id):
                raise ValueError(f"Registered component path does not match {selector}")
        selected_ids = config.selected_modules
        selected_component_ids = config.selected_components
        module_paths = dict(config.modules)
        effective = config
        if config.discover_modules:
            if config.module_ask and not (sys.stdin.isatty() and sys.stdout.isatty()):
                raise RuntimeError(
                    "Server --module-ask requires an interactive terminal"
                )
            root = config.foundation_path
            legacy_map = {
                (
                    Path(path) if Path(path).is_absolute() else root / path
                ).resolve(): module_id
                for path, module_id in config.legacy_module_ids.items()
            }
            resolutions = {
                module_id: (
                    Path(path) if Path(path).is_absolute() else root / path
                ).resolve()
                for module_id, path in config.resolved_modules.items()
            }
            report = discover_qwen3_modules(
                root,
                session._model,
                legacy_id_map=legacy_map,
                registered_modules=config.modules,
                resolved_duplicates=resolutions,
            )
            logger = logging.getLogger(__name__)
            for issue in report.issues:
                logger.warning(
                    "Qwen module discovery excluded %s (%s): %s",
                    issue.path.name,
                    issue.status,
                    issue.message,
                )
            for candidate in report.candidates:
                if (
                    not candidate.selectable
                    and candidate.status != "already_registered"
                ):
                    logger.warning(
                        "Qwen module discovery marked %s as %s: %s",
                        candidate.module_id or candidate.suggested_id,
                        candidate.status,
                        "; ".join(candidate.reasons),
                    )
            if config.module_ask:
                selected = select_modules_interactively(
                    report,
                    registered_ids=config.modules.keys(),
                )
                selected_ids = tuple(item for item in selected if "/" not in item)
                selected_component_ids = tuple(item for item in selected if "/" in item)
            selected = validate_discovered_selection(
                report,
                selected_ids,
                registered_ids=config.modules.keys(),
            )
            selected_set = set(selected_ids)
            conflicts = {
                candidate.module_id
                for candidate in report.candidates
                if candidate.status == "conflict"
            }
            conflicts.intersection_update(selected_set)
            if conflicts:
                raise ValueError(
                    f"Selected IDs conflict with explicit registrations: {sorted(conflicts)}"
                )
            for candidate in selected:
                if candidate.module_id not in module_paths:
                    module_paths[candidate.module_id] = candidate.path
                    session.load_module(candidate.path, module_id=candidate.module_id)
            active_component_keys = []
            for selector in selected_component_ids:
                logical_id, slash, component_id = selector.partition("/")
                matches = (
                    [
                        item
                        for item in report.format4_components
                        if (item.logical_module_id, item.component_id)
                        == (logical_id, component_id)
                    ]
                    if slash
                    else []
                )
                if len(matches) != 1:
                    raise ValueError(
                        f"Missing or ambiguous format-4 component: {selector}"
                    )
                candidate = matches[0]
                loaded = session._residency.load_format4_component(
                    candidate.path, component_id
                )
                if (
                    loaded.component["component_identity_sha256"]
                    != candidate.component_identity_sha256
                ):
                    raise ValueError(
                        f"Format-4 component changed while loading: {selector}"
                    )
                component_paths[selector] = candidate.path
                active_component_keys.append(loaded.key)
            # Validate explicit dependency closure before exposing startup-selected models.
            session.replace_active_composition(selected_ids, active_component_keys)
            if selected_ids or selected_component_ids:
                if config.startup_model_id in {
                    model.model_id for model in config.models
                }:
                    raise ValueError(
                        f"Startup model ID already exists: {config.startup_model_id}"
                    )
                startup_model = VirtualModel(
                    config.startup_model_id,
                    tuple(selected_ids),
                    "experimental_mechanical_interoperability_only",
                    built_in=True,
                    components=tuple(selected_component_ids),
                )
                effective = replace(
                    config,
                    modules=module_paths,
                    component_paths=component_paths,
                    models=config.models + (startup_model,),
                    module_qualification={
                        **config.module_qualification,
                        **{
                            candidate.module_id: "mechanical_interoperability_only"
                            for candidate in selected
                            if candidate.module_id not in config.module_qualification
                        },
                    },
                )
        return create_app(effective, session)
    except SelectionCancelled:
        session.close()
        raise
    except Exception:
        session.close()
        raise


class _TextStream:
    def __init__(self, tokenizer, stop: tuple[str, ...]):
        self.tokenizer = tokenizer
        self.stop = stop
        self.token_ids: list[int] = []
        self.emitted = ""
        self.stop_found = False

    def add(self, token_id: int) -> tuple[str, bool]:
        self.token_ids.append(token_id)
        decoded = self.tokenizer.decode(
            self.token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        matches = [(decoded.find(stop), stop) for stop in self.stop if stop in decoded]
        if matches:
            position, _ = min(matches)
            self.stop_found = True
            target = decoded[:position]
        else:
            # Keep the unfinished word buffered; tokenizers may revise partial UTF-8.
            hold = max((len(stop) for stop in self.stop), default=1) - 1
            safe_end = max(0, len(decoded) - hold)
            boundary = decoded.rfind(" ", 0, safe_end + 1)
            target = decoded[: boundary + 1] if boundary >= 0 else self.emitted
        if not target.startswith(self.emitted):
            raise RuntimeError("Tokenizer changed already streamed output")
        delta = target[len(self.emitted) :]
        self.emitted = target
        return delta, self.stop_found

    def finish(self) -> str:
        full = self.tokenizer.decode(
            self.token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        matches = [(full.find(stop), stop) for stop in self.stop if stop in full]
        if matches:
            full = full[: min(matches)[0]]
        if not full.startswith(self.emitted):
            raise RuntimeError("Final tokenizer output differs from streamed prefix")
        return full


class _Server:
    def __init__(self, config: Qwen3ServingConfig, session):
        self.config = config
        self.session = session
        self.residency = getattr(session, "_residency", None)
        self.residency_sessions = None
        self.residency_id = None
        if self.residency is not None:
            from ..runtime.residency import ModelResidencyManager

            self.residency_sessions = ModelResidencyManager()
            self.residency_id = self.residency_sessions.register_model(
                session._model,
                session_factory=lambda _model: self.residency.create_session(),
            )
        self.models = {model.model_id: model for model in config.models}
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=config.queue_capacity)
        self.worker: asyncio.Task | None = None
        self.stopping = False
        self.active_job: _Job | _ManagementJob | None = None
        self.request_limit = config.max_request_bytes
        self.context_limit = session.context_limit
        self.tokenizer = session._tokenizer
        self.reservations = {module_id: 0 for module_id in config.modules}
        self.reserved_tokens = 0
        self._active_jobs: list[_Job] = []
        self.active_modules: tuple[str, ...] = ()
        identity = json.dumps(
            getattr(session, "foundation_identity", {}),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        self.foundation_identity_sha256 = hashlib.sha256(identity).hexdigest()
        self.foundation_fingerprint = getattr(session, "foundation_fingerprint", "")
        self.module_info = {}
        self.component_keys = {}
        self.component_info = {}
        loaded_components = getattr(self.residency, "loaded_format4", {})
        for selector, path in config.component_paths.items():
            logical_id, _, component_id = selector.partition("/")
            matches = [
                key
                for key, value in loaded_components.items()
                if key[:2] == (logical_id, component_id)
                and value.path == Path(path).resolve()
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Registered component is missing or ambiguous: {selector}"
                )
            key = matches[0]
            self.component_keys[selector] = key
            loaded = loaded_components[key]
            self.component_info[selector] = {
                "id": selector,
                "logical_module_id": logical_id,
                "component_id": component_id,
                "component_type": loaded.component["component_type"],
                "component_identity_sha256": key[2],
                "tensor_fingerprint": loaded.component["tensor_fingerprint"],
                "qualification_status": loaded.qualification_status,
                "parameter_count": sum(
                    parameter.numel()
                    for branch in loaded.branches.values()
                    for parameter in branch.parameters()
                )
                + (
                    loaded.vector.numel() + loaded.bias.numel()
                    if loaded.vector is not None
                    else 0
                ),
                "tensor_payload_bytes": sum(
                    parameter.numel() * parameter.element_size()
                    for branch in loaded.branches.values()
                    for parameter in branch.parameters()
                )
                + (
                    loaded.vector.numel() * loaded.vector.element_size()
                    + loaded.bias.numel() * loaded.bias.element_size()
                    if loaded.vector is not None
                    else 0
                ),
                "parameter_dtype": "float32",
                "device": str(
                    loaded.vector.device
                    if loaded.vector is not None
                    else next(iter(loaded.branches.values())).U.device
                ),
                "loaded": True,
            }
        list_status = (
            getattr(self.residency, "list_loaded_modules", None)
            if self.residency is not None
            else getattr(session, "list_loaded_modules", lambda: ())
        )
        if list_status is None:
            list_status = getattr(session, "list_loaded_modules", lambda: ())
        for status in list_status():
            self.module_info[status.module_id] = {
                "id": status.module_id,
                "registered": True,
                "kind": "residual-swiglu",
                "format": status.format,
                "foundation_compatibility": {
                    "identity_sha256": self.foundation_identity_sha256,
                    "parameter_fingerprint": self.foundation_fingerprint,
                },
                "fingerprint": status.fingerprint,
                "parents": [
                    {"id": parent, "fingerprint": fingerprint}
                    for parent, fingerprint in status.parents
                ],
                "sites": list(status.targets),
                "parameter_count": status.parameter_count,
                "parameter_dtype": str(status.dtype).removeprefix("torch."),
                "tensor_payload_bytes": status.tensor_payload_bytes,
                "loaded": True,
                "device": str(status.device),
                "qualification_status": config.module_qualification.get(
                    status.module_id, "mechanical_interoperability_only"
                ),
            }
        if set(self.module_info) != set(config.modules):
            raise ValueError("Every registered module must be validated and loaded")

    async def start(self):
        self.worker = asyncio.create_task(self._worker(), name="qwen3-inference-worker")

    async def stop(self):
        self.stopping = True
        for job in self._active_jobs:
            job.cancel.set()
        if self.active_job is not None:
            self.active_job.cancel.set()
        while not self.queue.empty():
            job = self.queue.get_nowait()
            job.cancel.set()
            if isinstance(job, _Job):
                self._release(job)
                if job.stream:
                    job.events.put_nowait(
                        ("error", APIError(503, "Server is shutting down"))
                    )
                    job.events.put_nowait(("end", None))
            if job.done is not None and not job.done.done():
                if isinstance(job, _Job) and job.stream:
                    job.done.set_result(None)
                else:
                    job.done.set_exception(APIError(503, "Server is shutting down"))
            self.queue.task_done()
        if self.worker is not None:
            await self.worker
        await asyncio.to_thread(self.session.close)
        if self.residency_sessions is not None:
            await asyncio.to_thread(
                self.residency_sessions.unload_model, self.residency_id
            )

    async def _worker(self):
        active: list[_Job] = []
        self._active_jobs = active
        cursor = 0
        management = None
        while True:
            await self._discard_cancelled_waiters()
            if self.stopping and not active and management is None:
                return
            while management is None and len(active) < self.config.max_active_sessions:
                try:
                    incoming = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    incoming = None
                if incoming is None:
                    break
                if isinstance(incoming, _ManagementJob):
                    management = incoming
                elif isinstance(incoming, _Job):
                    incoming.started.set()
                    if incoming.cancel.is_set():
                        await self._finish_job(
                            incoming,
                            error=APIError(499, "Request cancelled before execution"),
                        )
                        self.queue.task_done()
                    else:
                        try:
                            await self._start_job(incoming)
                            if not incoming.generation_started:
                                self.active_job = incoming
                                try:
                                    legacy_result = await asyncio.to_thread(
                                        self._execute, incoming
                                    )
                                finally:
                                    self.active_job = None
                                if incoming.stream:
                                    incoming.events.put_nowait(("end", legacy_result))
                                if (
                                    incoming.done is not None
                                    and not incoming.done.done()
                                ):
                                    incoming.done.set_result(legacy_result)
                                self._release(incoming)
                                self.queue.task_done()
                                continue
                            active.append(incoming)
                            self.queue.task_done()
                        except Exception as exc:  # noqa: BLE001
                            await self._finish_job(incoming, error=exc)
                            self.queue.task_done()
            if management is not None and not active:
                job = management
                management = None
                job.started.set()
                if self.stopping or job.cancel.is_set():
                    if not job.done.done():
                        job.done.set_exception(
                            APIError(
                                503 if self.stopping else 499,
                                "Management operation cancelled",
                            )
                        )
                    self.queue.task_done()
                    continue
                self.active_job = job
                try:
                    result = await self._manage(job)
                    if not job.done.done():
                        job.done.set_result(result)
                except Exception as exc:  # noqa: BLE001
                    if not job.done.done():
                        job.done.set_exception(exc)
                finally:
                    self.active_job = None
                    self.queue.task_done()
                continue

            if not active:
                if self.stopping:
                    return
                await asyncio.sleep(0.01)
                continue

            if self.config.max_batch_size > 1 and any(
                job.prefill_pending for job in active
            ):
                cursor = await self._run_prefill_batch(active, cursor)
                continue

            if cursor >= len(active):
                cursor = 0
            job = active[cursor]
            self.active_job = job
            if job.cancel.is_set():
                result = job.result
                if result is None:
                    result = self._result_for(job, "cancelled")
                await self._finish_job(job, result=result)
                self.active_job = None
                active.pop(cursor)
                cursor = 0 if not active else cursor % len(active)
                continue
            if (
                job.stream
                and job.output_slots
                and not job.output_slots.acquire(blocking=False)
            ):
                now = time.monotonic()
                if job.backpressure_since is None:
                    job.backpressure_since = now
                elif (
                    now - job.backpressure_since
                    >= self.config.stream_backpressure_timeout_seconds
                ):
                    await self._finish_job(
                        job,
                        error=APIError(
                            429, "Streaming consumer exceeded backpressure limit"
                        ),
                    )
                    active.pop(cursor)
                    cursor = 0 if not active else cursor % len(active)
                    continue
                cursor = (cursor + 1) % len(active)
                await asyncio.sleep(0.001)
                continue
            job.backpressure_since = None
            if self.config.max_batch_size > 1 and hasattr(
                job.session, "stage_generation"
            ):
                cursor = await self._run_generation_batch(active, cursor, job)
                self.active_job = None
                continue
            try:
                step = await asyncio.to_thread(job.session.advance_generation)
                if step.token_id is not None:
                    job.generated_ids.append(step.token_id)
                    delta, found = job.text_stream.add(step.token_id)
                    if found:
                        job.cancel.set()
                    elif delta and job.stream:
                        job.events.put_nowait(("text", delta))
                    elif job.stream and job.output_slots:
                        job.output_slots.release()
                elif job.stream and job.output_slots:
                    job.output_slots.release()
                if step.done or job.cancel.is_set():
                    job.result = self._result_for(job, step.finish_reason)
                    await self._finish_job(job, result=job.result)
                    active.pop(cursor)
                    cursor = 0 if not active else cursor % len(active)
                else:
                    cursor = (cursor + 1) % len(active)
            except Exception as exc:  # noqa: BLE001 - isolate failures to this request
                await self._finish_job(job, error=exc)
                active.pop(cursor)
                cursor = 0 if not active else cursor % len(active)
            finally:
                self.active_job = None

    async def _run_prefill_batch(self, active, cursor):
        from ..runtime.qwen3_batching import (
            Qwen3BatchStateError,
            _batch_sequence_length,
            batch_compatibility_key,
            prefill_sessions,
        )

        order = active[cursor:] + active[:cursor]
        pending = [job for job in order if job.prefill_pending]
        cancelled = [job for job in pending if job.cancel.is_set()]
        for job in cancelled:
            await self._finish_job(job, result=self._result_for(job, "cancelled"))
            active.remove(job)
        pending = [job for job in pending if job not in cancelled]
        if not pending:
            return 0 if not active else cursor % len(active)

        leader = pending[0]
        try:
            key = batch_compatibility_key(leader.session)
        except Exception as error:  # noqa: BLE001 - individual preparation failure
            await self._finish_job(leader, error=error)
            active.remove(leader)
            return 0 if not active else cursor % len(active)
        group = [leader]
        lengths = [_batch_sequence_length(leader.session)]
        for candidate in pending[1:]:
            if len(group) >= self.config.max_batch_size:
                break
            try:
                if batch_compatibility_key(candidate.session) == key:
                    candidate_length = _batch_sequence_length(candidate.session)
                    candidate_lengths = [*lengths, candidate_length]
                    if _within_batch_limits(self.config, key, candidate_lengths):
                        group.append(candidate)
                        lengths.append(candidate_length)
            except Qwen3BatchStateError:
                continue
            except Exception as error:  # noqa: BLE001 - isolate an invalid batch member
                await self._finish_job(candidate, error=error)
                active.remove(candidate)

        self.active_job = leader
        try:
            committed = await asyncio.to_thread(
                prefill_sessions,
                [job.session for job in group],
                [job.cancel for job in group],
            )
        except Exception as error:  # noqa: BLE001 - shared prefill failure
            for job in group:
                await self._finish_job(job, error=error)
                active.remove(job)
            return 0 if not active else cursor % len(active)
        finally:
            self.active_job = None
        for job, did_commit in zip(group, committed, strict=True):
            job.prefill_pending = False
            if not did_commit:
                await self._finish_job(job, result=self._result_for(job, "cancelled"))
                active.remove(job)
        return 0 if not active else cursor % len(active)

    async def _run_generation_batch(self, active, cursor, leader):
        from ..runtime.qwen3_batching import (
            Qwen3BatchStateError,
            _batch_sequence_length,
            advance_generation_batch,
            batch_compatibility_key,
        )

        order = active[cursor:] + active[:cursor]
        try:
            key = batch_compatibility_key(leader.session)
        except Exception as error:  # noqa: BLE001 - fail selected request only
            await self._finish_job(leader, error=error)
            active.remove(leader)
            return 0 if not active else cursor % len(active)
        group = [leader]
        lengths = [_batch_sequence_length(leader.session)]
        reserved_slots = {
            leader.request_id: bool(leader.stream and leader.output_slots)
        }
        for candidate in order[1:]:
            if len(group) >= self.config.max_batch_size:
                break
            if (
                candidate.prefill_pending
                or candidate.cancel.is_set()
                or candidate.session is None
            ):
                continue
            if candidate.stream and candidate.output_slots:
                if not candidate.output_slots.acquire(blocking=False):
                    if candidate.backpressure_since is None:
                        candidate.backpressure_since = time.monotonic()
                    continue
                candidate.backpressure_since = None
                reserved_slots[candidate.request_id] = True
            try:
                if batch_compatibility_key(candidate.session) == key:
                    candidate_length = _batch_sequence_length(candidate.session)
                    candidate_lengths = [*lengths, candidate_length]
                    if _within_batch_limits(self.config, key, candidate_lengths):
                        group.append(candidate)
                        lengths.append(candidate_length)
                    elif reserved_slots.get(candidate.request_id):
                        candidate.output_slots.release()
                        reserved_slots.pop(candidate.request_id, None)
                elif reserved_slots.get(candidate.request_id):
                    candidate.output_slots.release()
                    reserved_slots.pop(candidate.request_id, None)
            except Qwen3BatchStateError:
                if reserved_slots.get(candidate.request_id):
                    candidate.output_slots.release()
                    reserved_slots.pop(candidate.request_id, None)
            except Exception as error:  # noqa: BLE001 - isolate an invalid batch member
                if reserved_slots.get(candidate.request_id):
                    candidate.output_slots.release()
                    reserved_slots.pop(candidate.request_id, None)
                await self._finish_job(candidate, error=error)
                active.remove(candidate)

        self.active_job = leader
        try:
            steps = await asyncio.to_thread(
                advance_generation_batch,
                [job.session for job in group],
                [job.cancel for job in group],
            )
        except Exception as error:  # noqa: BLE001 - shared forward failure
            for job in group:
                if reserved_slots.get(job.request_id):
                    job.output_slots.release()
                await self._finish_job(job, error=error)
                active.remove(job)
            self.active_job = None
            return 0 if not active else cursor % len(active)
        finally:
            self.active_job = None

        removed = []
        for job, step in zip(group, steps, strict=True):
            try:
                if isinstance(step, BaseException):
                    if reserved_slots.get(job.request_id):
                        job.output_slots.release()
                    await self._finish_job(job, error=step)
                    removed.append(job)
                    continue
                finished = await self._finish_batch_step(job, step)
                if finished:
                    removed.append(job)
            except Exception as error:  # noqa: BLE001 - isolate output failures
                if reserved_slots.get(job.request_id):
                    try:
                        job.output_slots.release()
                    except ValueError:
                        pass
                await self._finish_job(job, error=error)
                removed.append(job)

        ring = active[cursor:] + active[:cursor]
        next_request = next(
            (job for job in ring[1:] if job not in group and job not in removed),
            next((job for job in group if job not in removed), None),
        )
        remaining = [job for job in active if job not in group and job not in removed]
        remaining.extend(job for job in group if job not in removed)
        active[:] = remaining
        return 0 if next_request is None else active.index(next_request)

    async def _finish_batch_step(self, job, step):
        if step.token_id is not None:
            job.generated_ids.append(step.token_id)
            delta, found = job.text_stream.add(step.token_id)
            if found:
                job.cancel.set()
            elif delta and job.stream:
                job.events.put_nowait(("text", delta))
            elif job.stream and job.output_slots:
                job.output_slots.release()
        elif job.stream and job.output_slots:
            job.output_slots.release()
        if step.done or job.cancel.is_set():
            job.result = self._result_for(job, step.finish_reason)
            await self._finish_job(job, result=job.result)
            return True
        return False

    async def _discard_cancelled_waiters(self):
        waiting, cancelled = [], []
        while True:
            try:
                job = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            (cancelled if job.cancel.is_set() else waiting).append(job)
            self.queue.task_done()
        for job in waiting:
            self.queue.put_nowait(job)
        for job in cancelled:
            if isinstance(job, _Job):
                await self._finish_job(
                    job, error=APIError(499, "Request cancelled while waiting")
                )
            elif not job.done.done():
                job.done.set_exception(APIError(499, "Management operation cancelled"))

    async def _start_job(self, job: _Job):
        unloaded = [
            item for item in job.model.modules if not self.module_info[item]["loaded"]
        ]
        if unloaded:
            raise APIError(
                409,
                f"Composition modules are not loaded: {unloaded}",
                code="module_not_loaded",
            )
        if self.residency is None:
            job.session = self.session
        else:
            job.residency_session_id = await asyncio.to_thread(
                self.residency_sessions.create_session, self.residency_id
            )
            job.session = self.residency_sessions.get_session(job.residency_session_id)
        if not hasattr(job.session, "start_generation"):
            return
        job.text_stream = _TextStream(self.tokenizer, job.stop)
        job.output_slots = threading.BoundedSemaphore(self.config.stream_buffer_tokens)
        component_keys = [self.component_keys[item] for item in job.model.components]
        await asyncio.to_thread(
            _apply_session_composition,
            job.session,
            job.model.modules,
            component_keys,
        )
        tokens = torch.tensor(
            [job.input_ids], dtype=torch.long, device=job.session.device
        )
        batch_stage = self.config.max_batch_size > 1 and hasattr(
            job.session, "stage_generation"
        )
        stage = (
            job.session.stage_generation
            if batch_stage
            else job.session.start_generation
        )
        await asyncio.to_thread(
            stage,
            tokens,
            max_new_tokens=job.max_tokens,
            use_cache=self.config.use_cache,
            temperature=job.temperature,
            top_p=job.top_p,
            cancel_event=job.cancel,
        )
        job.generation_started = True
        job.prefill_pending = batch_stage

    def _result_for(self, job: _Job, finish_reason: str | None):
        text = job.text_stream.finish()
        stop_ids = set()
        eos = job.session._model.config.eos_token_id
        stop_ids.update(eos if isinstance(eos, list) else [eos])
        im_end = job.session._tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)
        reason = (
            "stop"
            if job.text_stream.stop_found
            or (job.generated_ids and job.generated_ids[-1] in stop_ids)
            else finish_reason or "length"
        )
        return {
            "text": text,
            "generated_ids": list(job.generated_ids),
            "finish_reason": reason,
            "prompt_tokens": len(job.input_ids),
            "completion_tokens": len(job.generated_ids),
            "composition": list(job.model.modules),
        }

    async def _finish_job(self, job: _Job, *, result=None, error=None):
        try:
            if job.residency_session_id is not None:
                try:
                    await asyncio.to_thread(
                        self.residency_sessions.close_session,
                        job.residency_session_id,
                    )
                except Exception as exc:  # noqa: BLE001 - always release reservations
                    error = error or exc
                job.residency_session_id = None
                job.session = None
        finally:
            self._release(job)
        if error is not None:
            if job.stream:
                job.events.put_nowait(("error", error))
                job.events.put_nowait(("end", None))
            if job.done is not None and not job.done.done():
                if job.stream:
                    job.done.set_result(None)
                else:
                    job.done.set_exception(error)
        else:
            if job.stream:
                if result:
                    delta = result["text"][len(job.text_stream.emitted) :]
                    if delta:
                        job.events.put_nowait(("text_final", delta))
                job.events.put_nowait(("end", result))
            if job.done is not None and not job.done.done():
                job.done.set_result(result)

    def _release(self, job: _Job):
        for module_id in job.reserved_modules:
            self.reservations[module_id] -= 1
        job.reserved_modules = ()
        if job.reserved_tokens:
            self.reserved_tokens -= job.reserved_tokens
            job.reserved_tokens = 0

    async def _manage(self, job: _ManagementJob):
        action, data = job.action, job.payload
        if action == "load":
            module_id = data["id"]
            if self.module_info[module_id]["loaded"]:
                return {
                    "module": self._module_payload(module_id),
                    "already_loaded": True,
                }
            missing = [
                parent["id"]
                for parent in self.module_info[module_id]["parents"]
                if not self.module_info[parent["id"]]["loaded"]
            ]
            if missing:
                raise APIError(
                    409, f"Required parent modules are unloaded: {sorted(missing)}"
                )
            try:
                status = await asyncio.to_thread(
                    self.session.load_module,
                    self.config.modules[module_id],
                    module_id=module_id,
                    expected_fingerprint=self.module_info[module_id]["fingerprint"],
                )
            except Exception as exc:
                raise APIError(409, "Module validation or loading failed") from exc
            record = self.module_info[module_id]
            if (
                status.format != record["format"]
                or status.parents
                != tuple(
                    (parent["id"], parent["fingerprint"])
                    for parent in record["parents"]
                )
                or tuple(status.targets) != tuple(record["sites"])
                or status.parameter_count != record["parameter_count"]
                or status.tensor_payload_bytes != record["tensor_payload_bytes"]
                or str(status.dtype).removeprefix("torch.") != record["parameter_dtype"]
            ):
                await asyncio.to_thread(self.session.unload_module, module_id)
                raise APIError(409, "Loaded module metadata differs from registration")
            record["loaded"] = True
            record["device"] = str(status.device)
            return {"module": self._module_payload(module_id), "already_loaded": False}
        if action == "unload":
            module_id = data["id"]
            if self.reservations[module_id]:
                raise APIError(
                    409, "Module is reserved by an admitted inference request"
                )
            if not self.module_info[module_id]["loaded"]:
                return {
                    "module": self._module_payload(module_id),
                    "already_unloaded": True,
                }
            dependents = [
                item["id"]
                for item in self.module_info.values()
                if item["loaded"]
                and any(parent["id"] == module_id for parent in item["parents"])
            ]
            if dependents:
                raise APIError(
                    409,
                    f"Loaded dependent modules prevent unloading: {sorted(dependents)}",
                )
            before = self.module_info[module_id]["tensor_payload_bytes"]
            try:
                await asyncio.to_thread(self.session.unload_module, module_id)
            except Exception as exc:
                raise APIError(409, f"Module cannot be unloaded: {exc}") from exc
            self.module_info[module_id]["loaded"] = False
            self.module_info[module_id]["device"] = None
            return {
                "module_id": module_id,
                "loaded": False,
                "tensor_payload_bytes_released": before,
                "allocator_reservation_bytes_released": None,
                "allocator_reservation_status": "not_measured",
            }
        if action == "register_composition":
            model_id = data["id"]
            if model_id in self.models:
                raise APIError(409, "Composition ID is already registered")
            modules = self._validate_module_set(data["modules"])
            components = self._validate_component_set(data.get("components", []))
            if set(modules).intersection(item.split("/", 1)[0] for item in components):
                raise APIError(
                    409,
                    "A logical module cannot have both legacy and format-4 providers active",
                )
            qualification = (
                "experimental_composition"
                if any(
                    "experimental" in self.module_info[item]["qualification_status"]
                    for item in modules
                )
                else "mechanical_interoperability_only"
            )
            model = VirtualModel(
                model_id,
                modules,
                qualification,
                built_in=False,
                components=components,
            )
            self.models[model_id] = model
            return self._composition_payload(model)
        if action == "delete_composition":
            model_id = data["id"]
            model = self.models.get(model_id)
            if model is None:
                raise APIError(404, "Unknown composition", code="model_not_found")
            if model.built_in:
                raise APIError(409, "Configured compositions are protected")
            del self.models[model_id]
            return {"id": model_id, "deleted": True}
        raise APIError(400, "Unknown management operation")

    def _validate_module_set(self, module_ids):
        if not isinstance(module_ids, list) or any(
            not isinstance(item, str) for item in module_ids
        ):
            raise APIError(400, "modules must be an array of registered module IDs")
        if len(set(module_ids)) != len(module_ids):
            raise APIError(400, "Composition contains duplicate module IDs")
        unknown = set(module_ids) - self.module_info.keys()
        if unknown:
            raise APIError(
                404, f"Unknown modules: {sorted(unknown)}", code="module_not_found"
            )
        selected = set(module_ids)
        for module_id in selected:
            for parent in self.module_info[module_id]["parents"]:
                record = self.module_info.get(parent["id"])
                if record is None or record["fingerprint"] != parent["fingerprint"]:
                    raise APIError(
                        409,
                        f"Module {module_id} has an incompatible parent fingerprint",
                    )
                if parent["id"] not in selected:
                    raise APIError(
                        409, f"Module {module_id} requires parent {parent['id']}"
                    )
        return tuple(sorted(selected))

    def _validate_component_set(self, component_ids):
        if not isinstance(component_ids, list) or any(
            not isinstance(item, str) for item in component_ids
        ):
            raise APIError(
                400, "components must be an array of registered format-4 selectors"
            )
        if len(set(component_ids)) != len(component_ids):
            raise APIError(400, "Composition contains duplicate components")
        if not component_ids:
            return ()
        unknown = set(component_ids) - self.component_keys.keys()
        if unknown:
            raise APIError(
                404,
                f"Unknown components: {sorted(unknown)}",
                code="component_not_found",
            )
        keys = [self.component_keys[item] for item in sorted(component_ids)]
        try:
            self.residency.validate_format4_composition(keys)
        except ValueError as exc:
            raise APIError(409, str(exc), code="invalid_composition") from exc
        return tuple(sorted(component_ids))

    def _module_payload(self, module_id):
        value = dict(self.module_info[module_id])
        active = (
            getattr(self.residency, "active_module_ids", frozenset())
            if self.residency is not None
            else frozenset(self.active_modules)
        )
        value["active"] = module_id in active
        return value

    @staticmethod
    def _composition_payload(model):
        return {
            "id": model.model_id,
            "modules": list(model.modules),
            "components": list(model.components),
            "built_in": model.built_in,
            "qualification_status": model.qualification_status,
        }

    def _execute(self, job: _Job) -> dict:
        try:
            unloaded = [
                item
                for item in job.model.modules
                if not self.module_info[item]["loaded"]
            ]
            if unloaded:
                raise APIError(
                    409,
                    f"Composition modules are not loaded: {unloaded}",
                    code="module_not_loaded",
                )
            self.session.reset()
            component_keys = [
                self.component_keys[item] for item in job.model.components
            ]
            _apply_session_composition(self.session, job.model.modules, component_keys)
            self.active_modules = tuple(job.model.modules)
            if len(job.input_ids) > self.session.context_limit:
                raise APIError(
                    400,
                    "Prompt exceeds the model context limit",
                    code="context_length_exceeded",
                )
            if len(job.input_ids) + job.max_tokens > self.session.context_limit:
                raise APIError(
                    400,
                    "Prompt plus max_tokens exceeds the model context limit",
                    code="context_length_exceeded",
                )
            text_stream = _TextStream(self.session._tokenizer, job.stop)
            loop = job.loop

            def on_token(token_id: int):
                delta, found = text_stream.add(token_id)
                if found:
                    job.cancel.set()
                if job.stream and delta:
                    asyncio.run_coroutine_threadsafe(
                        job.events.put(("text", delta)), loop
                    ).result()

            generated = self.session.generate(
                torch.tensor(
                    [job.input_ids], dtype=torch.long, device=self.session.device
                ),
                max_new_tokens=job.max_tokens,
                use_cache=self.config.use_cache,
                temperature=job.temperature,
                top_p=job.top_p,
                on_token=on_token,
                cancel_event=job.cancel,
            )[0].tolist()
            text = text_stream.finish()
            if job.stream:
                delta = text[len(text_stream.emitted) :]
                if delta:
                    asyncio.run_coroutine_threadsafe(
                        job.events.put(("text", delta)), loop
                    ).result()
            stop_ids = set()
            eos = self.session._model.config.eos_token_id
            stop_ids.update(eos if isinstance(eos, list) else [eos])
            im_end = self.session._tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0:
                stop_ids.add(im_end)
            if text_stream.stop_found or (generated and generated[-1] in stop_ids):
                finish_reason = "stop"
            else:
                finish_reason = "length"
            return {
                "text": text,
                "generated_ids": generated,
                "finish_reason": finish_reason,
                "prompt_tokens": len(job.input_ids),
                "completion_tokens": len(generated),
                "composition": list(job.model.modules),
            }
        finally:
            try:
                self.session.reset()
            finally:
                self.session.replace_active_modules(())
                self.active_modules = ()

    async def admit(self, job: _Job):
        if self.stopping:
            raise APIError(503, "Server is shutting down")
        reservation = len(job.input_ids) + job.max_tokens
        if (
            self.reserved_tokens + reservation
            > self.config.max_aggregate_context_tokens
        ):
            raise APIError(
                429, "Aggregate token-state limit is full", code="server_busy"
            )
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise APIError(429, "Inference queue is full", code="server_busy") from exc
        job.reserved_modules = tuple(job.model.modules)
        job.reserved_tokens = reservation
        self.reserved_tokens += reservation
        for module_id in job.reserved_modules:
            self.reservations[module_id] += 1

    async def manage(self, action: str, payload: dict):
        if self.stopping:
            raise APIError(503, "Server is shutting down")
        loop = asyncio.get_running_loop()
        job = _ManagementJob(action, payload, loop, loop.create_future())
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise APIError(429, "Management queue is full", code="server_busy") from exc
        try:
            return await job.done
        except asyncio.CancelledError:
            job.cancel.set()
            raise


def _error_response(error: APIError, request_id: str):
    kind = "authentication_error" if error.status == 401 else "invalid_request_error"
    return JSONResponse(
        {
            "error": {
                "message": str(error),
                "type": kind,
                "param": None,
                "code": error.code,
            }
        },
        status_code=error.status,
        headers={"x-request-id": request_id},
    )


async def _body(request: Request, maximum: int) -> dict:
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > maximum:
            raise APIError(413, "Request body is too large", code="request_too_large")
        chunks.append(chunk)
    try:
        value = json.loads(b"".join(chunks))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise APIError(400, "Request body must be valid JSON") from exc
    if not isinstance(value, dict):
        raise APIError(400, "Request body must be a JSON object")
    return value


def _request_values(body: dict, mode: str, server: _Server):
    allowed = {
        "model",
        "stream",
        "max_tokens",
        "temperature",
        "top_p",
        "stop",
        "n",
        "stream_options",
        "modules",
        "components",
    }
    if mode == "chat":
        allowed.add("chat_template_kwargs")
    allowed.add("messages" if mode == "chat" else "prompt")
    unsupported = set(body) - allowed
    if unsupported:
        raise APIError(400, f"Unsupported request field: {min(unsupported)}")
    model_id = body.get("model")
    if not isinstance(model_id, str) or model_id not in server.models:
        raise APIError(404, "Unknown model", code="model_not_found")
    has_modules = "modules" in body
    has_components = "components" in body
    if (
        has_modules or has_components
    ) and model_id != server.config.foundation_model_id:
        raise APIError(
            400, "modules/components can only be used with the foundation model ID"
        )
    if has_modules or has_components:
        module_ids = server._validate_module_set(body.get("modules", []))
        component_ids = server._validate_component_set(body.get("components", []))
        model = VirtualModel(
            server.config.foundation_model_id,
            module_ids,
            "request_specific_composition",
            built_in=False,
            components=component_ids,
        )
    else:
        configured = server.models[model_id]
        module_ids = server._validate_module_set(list(configured.modules))
        component_ids = server._validate_component_set(list(configured.components))
        model = VirtualModel(
            configured.model_id,
            module_ids,
            configured.qualification_status,
            configured.built_in,
            component_ids,
        )
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise APIError(400, "stream must be a boolean")
    count = body.get("n", 1)
    if type(count) is not int or count != 1:
        raise APIError(400, "Only n=1 is supported")
    max_tokens = body.get("max_tokens", 128)
    if (
        type(max_tokens) is not int
        or not 1 <= max_tokens <= server.config.max_generation_tokens
    ):
        raise APIError(400, "max_tokens is outside the configured generation limit")
    temperature = body.get("temperature", server.config.default_temperature)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise APIError(400, "temperature must be between 0 and 2")
    top_p = body.get("top_p", server.config.default_top_p)
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise APIError(400, "top_p must be in (0, 1]")
    stop = body.get("stop", ())
    if isinstance(stop, str):
        stop = (stop,)
    if (
        not isinstance(stop, (tuple, list))
        or len(stop) > 4
        or ("stop" in body and not stop)
        or any(
            not isinstance(item, str) or not item or len(item) > 256 for item in stop
        )
    ):
        raise APIError(
            400, "stop must be a nonempty string or up to four nonempty strings"
        )
    stream_options = body.get("stream_options", {})
    if (
        not isinstance(stream_options, dict)
        or set(stream_options) - {"include_usage"}
        or type(stream_options.get("include_usage", False)) is not bool
    ):
        raise APIError(400, "Only stream_options.include_usage is supported")
    tokenizer = server.tokenizer
    if mode == "chat":
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise APIError(400, "messages must be a nonempty array")
        for message in messages:
            if not isinstance(message, dict) or set(message) - {
                "role",
                "content",
                "name",
            }:
                raise APIError(
                    400,
                    "Each message must contain only role, content, and optional name",
                )
            role = message.get("role")
            if not isinstance(role, str) or role not in {
                "system",
                "developer",
                "user",
                "assistant",
            }:
                raise APIError(400, "Unsupported chat message role")
            if "name" in message and not isinstance(message["name"], str):
                raise APIError(400, "message name must be a string")
            if not isinstance(message.get("content"), str):
                raise APIError(400, "Only text message content is supported")
        template_kwargs = body.get("chat_template_kwargs", {})
        if not isinstance(template_kwargs, dict) or set(template_kwargs) - {
            "enable_thinking"
        }:
            raise APIError(
                400, "Only chat_template_kwargs.enable_thinking is supported"
            )
        if "enable_thinking" in template_kwargs and type(
            template_kwargs["enable_thinking"]
        ) is not bool:
            raise APIError(
                400, "chat_template_kwargs.enable_thinking must be a boolean"
            )
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                **template_kwargs,
            )
            ids = (
                encoded[0].tolist()
                if hasattr(encoded, "tolist")
                else encoded["input_ids"][0].tolist()
            )
        except Exception as exc:
            raise APIError(
                400, f"Could not apply the local chat template: {exc}"
            ) from exc
    else:
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise APIError(400, "prompt must be a string")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            raise APIError(400, "prompt must tokenize to at least one token")
    if len(ids) + max_tokens > server.context_limit:
        raise APIError(
            400,
            "Prompt plus max_tokens exceeds the model context limit",
            code="context_length_exceeded",
        )
    options = body.get("stream_options", {})
    return (
        model,
        ids,
        stream,
        max_tokens,
        float(temperature),
        float(top_p),
        tuple(stop),
        bool(options.get("include_usage", False)),
    )


def _apply_session_composition(session, modules, component_keys):
    replace = getattr(session, "replace_active_composition", None)
    if replace is not None:
        return replace(modules, component_keys)
    if component_keys:
        raise RuntimeError(
            "This inference session does not support format-4 components"
        )
    return session.replace_active_modules(modules)


def create_app(
    config: Qwen3ServingConfig,
    session,
    *,
    close_session_on_shutdown: bool = True,
) -> Starlette:
    original_modules = session.active_modules
    original_components = getattr(session, "active_components", ())
    try:
        for model in config.models:
            component_keys = []
            for selector in model.components:
                pair = tuple(selector.split("/", 1))
                residency = getattr(session, "_residency", None)
                if residency is None:
                    raise ValueError(
                        f"Model component is not supported by this session: {selector}"
                    )
                matches = [key for key in residency.loaded_format4 if key[:2] == pair]
                if len(matches) != 1:
                    raise ValueError(
                        f"Model component is missing or ambiguous: {selector}"
                    )
                component_keys.append(matches[0])
            _apply_session_composition(session, model.modules, component_keys)
    except Exception:
        _apply_session_composition(session, original_modules, original_components)
        raise
    _apply_session_composition(session, original_modules, original_components)
    server = _Server(config, session)

    @asynccontextmanager
    async def lifespan(app):
        await server.start()
        try:
            yield
        finally:
            if close_session_on_shutdown:
                await server.stop()

    def authenticated(request: Request) -> bool:
        if not config.api_key:
            return True
        expected = f"Bearer {config.api_key}"
        return hmac.compare_digest(request.headers.get("authorization", ""), expected)

    def administrator(request: Request) -> bool:
        if not config.admin_api_key:
            raise APIError(403, "Administrative endpoints are disabled")
        return hmac.compare_digest(
            request.headers.get("authorization", ""),
            f"Bearer {config.admin_api_key}",
        )

    async def health(request: Request):
        return JSONResponse(
            {
                "status": "ok",
                "worker": "single",
                "execution_workers": 1,
                "max_active_sessions": config.max_active_sessions,
                "max_batch_size": config.max_batch_size,
                "max_batch_token_positions": config.max_batch_token_positions,
                "max_batch_padding_fraction": config.max_batch_padding_fraction,
                "max_batch_cache_token_positions": config.max_batch_cache_token_positions,
                "max_batch_cache_padding_fraction": config.max_batch_cache_padding_fraction,
                "max_batch_cache_staging_bytes": config.max_batch_cache_staging_bytes,
                "enable_variable_length_cached_batching": config.enable_variable_length_cached_batching,
                "active_sessions": len(server._active_jobs),
                "queued": server.queue.qsize(),
                "models": list(server.models),
            }
        )

    async def models_endpoint(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        if not authenticated(request):
            return _error_response(APIError(401, "Invalid bearer token"), request_id)
        now = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": model.model_id,
                        "object": "model",
                        "created": now,
                        "owned_by": "local",
                        "qualification_status": model.qualification_status,
                    }
                    for model in server.models.values()
                ],
            },
            headers={"x-request-id": request_id},
        )

    async def modules_endpoint(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        if not authenticated(request):
            return _error_response(APIError(401, "Invalid bearer token"), request_id)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    server._module_payload(item) for item in sorted(server.module_info)
                ],
            },
            headers={"x-request-id": request_id},
        )

    async def components_endpoint(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        if not authenticated(request):
            return _error_response(APIError(401, "Invalid bearer token"), request_id)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    server.component_info[key] for key in sorted(server.component_info)
                ],
            },
            headers={"x-request-id": request_id},
        )

    async def module_detail(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        if not authenticated(request):
            return _error_response(APIError(401, "Invalid bearer token"), request_id)
        module_id = request.path_params["id"]
        if module_id not in server.module_info:
            return _error_response(
                APIError(404, "Unknown module", code="module_not_found"), request_id
            )
        return JSONResponse(
            {"object": "module", "data": server._module_payload(module_id)},
            headers={"x-request-id": request_id},
        )

    async def module_mutation(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        try:
            if not administrator(request):
                return _error_response(
                    APIError(401, "Invalid administrator bearer token"), request_id
                )
            module_id = request.path_params["id"]
            if module_id not in server.module_info:
                raise APIError(404, "Unknown module", code="module_not_found")
            action = request.path_params["action"]
            if action == "unload" and server.reservations[module_id]:
                raise APIError(
                    409, "Module is reserved by an admitted inference request"
                )
            result = await server.manage(action, {"id": module_id})
            return JSONResponse(result, headers={"x-request-id": request_id})
        except APIError as exc:
            return _error_response(exc, request_id)

    async def compositions_endpoint(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        if not authenticated(request):
            return _error_response(APIError(401, "Invalid bearer token"), request_id)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    server._composition_payload(item) for item in server.models.values()
                ],
            },
            headers={"x-request-id": request_id},
        )

    async def composition_create(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        try:
            if not administrator(request):
                return _error_response(
                    APIError(401, "Invalid administrator bearer token"), request_id
                )
            body = await _body(request, server.request_limit)
            if set(body) not in ({"id", "modules"}, {"id", "modules", "components"}):
                raise APIError(
                    400,
                    "Composition body must contain id, modules, and optional components",
                )
            model_id = body["id"]
            if not isinstance(model_id, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model_id
            ):
                raise APIError(
                    400,
                    "Composition id must use letters, digits, dot, underscore, or hyphen",
                )
            result = await server.manage(
                "register_composition",
                {
                    "id": model_id,
                    "modules": body["modules"],
                    "components": body.get("components", []),
                },
            )
            return JSONResponse(
                result, status_code=201, headers={"x-request-id": request_id}
            )
        except APIError as exc:
            return _error_response(exc, request_id)

    async def composition_delete(request: Request):
        request_id = "req_" + uuid.uuid4().hex
        try:
            if not administrator(request):
                return _error_response(
                    APIError(401, "Invalid administrator bearer token"), request_id
                )
            result = await server.manage(
                "delete_composition", {"id": request.path_params["id"]}
            )
            return JSONResponse(result, headers={"x-request-id": request_id})
        except APIError as exc:
            return _error_response(exc, request_id)

    async def submit(request: Request, mode: str):
        request_id = "req_" + uuid.uuid4().hex
        if not authenticated(request):
            return _error_response(APIError(401, "Invalid bearer token"), request_id)
        try:
            body = await _body(request, server.request_limit)
            values = _request_values(body, mode, server)
            model, ids, stream, max_tokens, temperature, top_p, stop, include_usage = (
                values
            )
            job = _Job(
                request_id=request_id,
                model=model,
                mode=mode,
                input_ids=ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                stream=stream,
                include_usage=include_usage,
                loop=asyncio.get_running_loop(),
            )
            job.done = job.loop.create_future()
            await server.admit(job)
        except APIError as exc:
            return _error_response(exc, request_id)

        if stream:

            async def stream_body():
                completion_id = (
                    "chatcmpl-" if mode == "chat" else "cmpl-"
                ) + uuid.uuid4().hex
                created = int(time.time())
                complete = False

                def chunk(choice, *, usage=None):
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk"
                        if mode == "chat"
                        else "text_completion",
                        "created": created,
                        "model": model.model_id,
                        "choices": [choice],
                    }
                    if usage is not None:
                        payload["usage"] = usage
                    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

                try:
                    if mode == "chat":
                        yield chunk(
                            {
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": None,
                            }
                        )
                    while True:
                        kind, payload = await job.events.get()
                        if kind == "text" and job.output_slots:
                            job.output_slots.release()
                        if kind in {"text", "text_final"}:
                            choice = (
                                {
                                    "index": 0,
                                    "delta": {"content": payload},
                                    "finish_reason": None,
                                }
                                if mode == "chat"
                                else {
                                    "index": 0,
                                    "text": payload,
                                    "finish_reason": None,
                                }
                            )
                            yield chunk(choice)
                        elif kind == "error":
                            error = (
                                payload
                                if isinstance(payload, APIError)
                                else APIError(500, "Inference failed")
                            )
                            yield (
                                "data: "
                                + json.dumps(
                                    {
                                        "error": {
                                            "message": str(error),
                                            "type": "server_error",
                                            "code": error.code,
                                        }
                                    }
                                )
                                + "\n\n"
                            )
                        elif kind == "end":
                            complete = True
                            if payload is not None:
                                choice = (
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": payload["finish_reason"],
                                    }
                                    if mode == "chat"
                                    else {
                                        "index": 0,
                                        "text": "",
                                        "finish_reason": payload["finish_reason"],
                                    }
                                )
                                usage = {
                                    "prompt_tokens": payload["prompt_tokens"],
                                    "completion_tokens": payload["completion_tokens"],
                                    "total_tokens": payload["prompt_tokens"]
                                    + payload["completion_tokens"],
                                }
                                yield chunk(
                                    choice, usage=usage if include_usage else None
                                )
                            yield "data: [DONE]\n\n"
                            return
                finally:
                    if not complete:
                        job.cancel.set()
                        # Drain bounded output until inference actually stops.
                        while not job.done.done():
                            try:
                                await asyncio.wait_for(job.events.get(), timeout=0.25)
                            except TimeoutError:
                                continue

            return StreamingResponse(
                stream_body(),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-request-id": request_id},
            )

        try:
            result = await job.done
        except asyncio.CancelledError:
            job.cancel.set()
            raise
        except APIError as exc:
            return _error_response(exc, request_id)
        except Exception:  # noqa: BLE001 - do not expose model or filesystem details
            return _error_response(APIError(500, "Inference failed"), request_id)
        completion_id = ("chatcmpl-" if mode == "chat" else "cmpl-") + uuid.uuid4().hex
        usage = {
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
        }
        choice = (
            {
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": result["finish_reason"],
            }
            if mode == "chat"
            else {
                "index": 0,
                "text": result["text"],
                "finish_reason": result["finish_reason"],
            }
        )
        response = {
            "id": completion_id,
            "object": "chat.completion" if mode == "chat" else "text_completion",
            "created": int(time.time()),
            "model": model.model_id,
            "choices": [choice],
            "usage": usage,
        }
        return JSONResponse(response, headers={"x-request-id": request_id})

    async def chat(request: Request):
        return await submit(request, "chat")

    async def completion(request: Request):
        return await submit(request, "completion")

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", models_endpoint, methods=["GET"]),
            Route("/v1/modules", modules_endpoint, methods=["GET"]),
            Route("/v1/components", components_endpoint, methods=["GET"]),
            Route("/v1/modules/{id}", module_detail, methods=["GET"]),
            Route("/v1/modules/{id}/{action}", module_mutation, methods=["POST"]),
            Route("/v1/compositions", compositions_endpoint, methods=["GET"]),
            Route("/v1/compositions", composition_create, methods=["POST"]),
            Route("/v1/compositions/{id}", composition_delete, methods=["DELETE"]),
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/completions", completion, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
    app.state.qwen3_server = server
    return app


def require_remote_auth(host: str, api_key: str | None, unsafe_no_auth: bool) -> None:
    if host.lower() == "localhost":
        loopback = True
    else:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
    if not loopback and not api_key and not unsafe_no_auth:
        raise ValueError(
            "Non-loopback binding requires an API key or explicit unsafe override"
        )
