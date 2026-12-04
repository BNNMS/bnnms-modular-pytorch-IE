"""Inference-time module primitives."""

from .qwen3_discovery import (
    DiscoveryIssue,
    DiscoveryReport,
    ModuleCandidate,
    SelectionCancelled,
    discover_qwen3_modules,
    select_modules_interactively,
    validate_discovered_selection,
)
from .qwen3_residual import LoadedResidualModule, load_qwen3_residual_module

__all__ = [
    "DiscoveryIssue",
    "DiscoveryReport",
    "LoadedResidualModule",
    "ModuleCandidate",
    "SelectionCancelled",
    "discover_qwen3_modules",
    "load_qwen3_residual_module",
    "select_modules_interactively",
    "validate_discovered_selection",
]
