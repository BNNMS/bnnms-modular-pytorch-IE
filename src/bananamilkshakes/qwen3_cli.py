"""Interactive single-session chat with local modular Qwen3 checkpoints."""

from __future__ import annotations

import argparse
import math
import shlex
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="local Qwen3 checkpoint directory")
    parser.add_argument(
        "--device", default="cpu", help="cpu, rocm, rocm:N, or cuda:N on ROCm"
    )
    parser.add_argument("--module", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--activate", action="append", default=[], metavar="ID")
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument(
        "--module-ask",
        action="store_true",
        help="discover modules and select interactively",
    )
    startup.add_argument(
        "--discover-modules",
        action="store_true",
        help="enable metadata-only module discovery",
    )
    parser.add_argument("--select-module", action="append", default=[], metavar="ID")
    parser.add_argument(
        "--select-component",
        action="append",
        default=[],
        metavar="LOGICAL/COMPONENT[=PATH]",
    )
    parser.add_argument(
        "--legacy-module-id",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="explicit ID mapping for a discovered format-1 module",
    )
    parser.add_argument(
        "--resolve-module",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="choose one path when discovered candidates share an ID",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--context-size",
        type=int,
        help="cap context at or below the native model limit",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="0 uses greedy decoding"
    )
    parser.add_argument("--top-p", type=float, default=1.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cached", action="store_true", help="use experimental cached continuation"
    )
    mode.add_argument(
        "--uncached",
        action="store_true",
        help="recompute the full history for each token (default)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="disable thinking tags in chat templates (passes enable_thinking=False)",
    )
    return parser


def parse_module_spec(value: str) -> tuple[str, str]:
    module_id, separator, path = value.partition("=")
    if not separator or not module_id or not path:
        raise argparse.ArgumentTypeError("--module must be ID=PATH")
    return module_id, path


def parse_id_path(value: str, *, option: str) -> tuple[str, str]:
    module_id, separator, path = value.partition("=")
    if not separator or not module_id or not path:
        raise argparse.ArgumentTypeError(f"{option} must be ID=PATH")
    return module_id, path


def resolve_device(value: str) -> torch.device:
    if value == "cpu":
        return torch.device("cpu")
    if value == "rocm":
        value = "cuda:0"
    elif value.startswith("rocm:"):
        value = "cuda:" + value.partition(":")[2]
    if not value.startswith("cuda:"):
        raise ValueError("device must be cpu, rocm, rocm:N, or cuda:N")
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError(
            "The selected ROCm device is unavailable in this PyTorch environment"
        )
    device = torch.device(value)
    if device.index is None or device.index >= torch.cuda.device_count():
        raise ValueError(f"ROCm device index is unavailable: {value}")
    return device


def parse_command(line: str) -> tuple[str, list[str]] | None:
    parts = shlex.split(line)
    if not parts or not parts[0].startswith("/"):
        return None
    return parts[0].lower(), parts[1:]


def execute_command(session, line: str, *, out=print, discovery_report=None) -> bool:
    """Run one slash command; return true when the caller should exit."""
    parsed = parse_command(line)
    if parsed is None:
        raise ValueError("Not a command")
    command, args = parsed
    if command in {"/exit", "/quit"}:
        if args:
            raise ValueError("Usage: /exit")
        return True
    if command == "/help":
        if args:
            raise ValueError("Usage: /help")
        out("/help /list /modules /load ID PATH /activate ID /deactivate ID /unload ID")
        out("/composition ID1 ID2 ... (no IDs clears composition)")
        out("/module ID activates; /module off ID deactivates")
        out(
            "/component LOGICAL/COMPONENT activates; /component off LOGICAL/COMPONENT detaches"
        )
        out("/component replace LOGICAL/COMPONENT=PATH explicitly replaces a provider")
        out("/reset /stats /exit")
    elif command in {"/list", "/modules"}:
        if args:
            raise ValueError(f"Usage: {command}")
        rows = session.list_loaded_modules()
        active = set(session.active_modules)
        out("Active: " + (", ".join(sorted(active)) or "none"))
        if discovery_report is not None:
            from bananamilkshakes.modules.qwen3_discovery import module_selection_error

            loaded = {row.module_id: row for row in rows}
            loaded_components = {
                row.key: row
                for row in session._residency.list_loaded_format4_components()
            }
            active_components = set(session.active_components)
            discovered_ids = set(discovery_report.by_id())
            for candidate in discovery_report.candidates:
                module_id = candidate.module_id or candidate.suggested_id or "unmapped"
                row = loaded.get(candidate.module_id)
                status = "active" if module_id in active else "inactive"
                residency = "loaded" if row else "unloaded"
                parents = ", ".join(parent for parent, _ in candidate.parents) or "none"
                out(
                    f"{module_id}: {status}, {residency}, {candidate.tensor_payload_bytes:,} payload bytes, requires={parents}, discovery={candidate.status}"
                )
                if candidate.reasons:
                    out(f"  reason: {'; '.join(candidate.reasons)}")
            for candidate in discovery_report.format4_components:
                key = candidate.key
                active = key in active_components
                resident = key in loaded_components
                dependencies = (
                    ", ".join(
                        f"{item['logical_module_id']}/{item['component_id']}"
                        for item in candidate.dependencies
                    )
                    or "none"
                )
                out(
                    f"{candidate.logical_module_id}/{candidate.component_id}: "
                    f"{'active' if active else 'inactive'}, {'loaded' if resident else 'unloaded'}, "
                    f"{candidate.tensor_payload_bytes:,} payload bytes, requires={dependencies}, "
                    f"qualification={candidate.qualification_status}, path={candidate.path}"
                )
            for issue in discovery_report.issues:
                if issue.status != "unrelated":
                    label = issue.module_id or issue.path.name
                    reason = (
                        module_selection_error(discovery_report, label)
                        if issue.module_id
                        else f"{issue.status}: {issue.message}"
                    )
                    out(f"Rejected {label}: {reason}")
        else:
            out("Available modules: discovery not enabled")
        for row in rows:
            if (
                command == "/list"
                and discovery_report is not None
                and row.module_id in discovered_ids
            ):
                continue
            out(
                f"{row.module_id}: {'active' if row.active else 'loaded'}, {row.parameter_count:,} params, {row.tensor_payload_bytes:,} payload bytes, {row.dtype}, {row.device}"
            )
        if not rows:
            out("No modules loaded")
        if command == "/list" and discovery_report is None:
            for item in session._residency.list_loaded_format4_components():
                out(f"{item.logical_module_id}/{item.component_id}: loaded")
    elif command == "/component":
        if len(args) == 1:
            if discovery_report is None:
                raise ValueError(
                    "Enable module discovery to activate discovered components"
                )
            from bananamilkshakes.modules.qwen3_discovery import (
                resolve_format4_component,
            )

            candidate = resolve_format4_component(discovery_report, args[0])
            loaded = session._residency.load_format4_component(
                candidate.path, candidate.component_id
            )
            session.activate_format4_component(loaded.key)
            out(
                "Active components: "
                + ", ".join(f"{a}/{b}" for a, b, _ in session.active_components)
            )
        elif len(args) == 2 and args[0].lower() == "off":
            logical_id, slash, component_id = args[1].partition("/")
            if not slash:
                raise ValueError("Usage: /component off LOGICAL/COMPONENT")
            session.deactivate_format4_component(logical_id, component_id)
            out(
                "Active components: "
                + ", ".join(f"{a}/{b}" for a, b, _ in session.active_components)
            )
        elif len(args) == 2 and args[0].lower() == "replace":
            spec, separator, path_text = args[1].partition("=")
            logical_id, slash, component_id = spec.partition("/")
            if not separator or not slash:
                raise ValueError("Usage: /component replace LOGICAL/COMPONENT=PATH")
            item = session._residency.load_format4_component(path_text, component_id)
            if item.pair != (logical_id, component_id):
                raise ValueError(
                    "The selected checkpoint does not provide the requested component"
                )
            current = {(a, b): identity for a, b, identity in session.active_components}
            current[item.pair] = item.component["component_identity_sha256"]
            if item.component["component_type"] == "qwen3.eos_logit_residual":
                session.replace_format4_eos(item.key)
            else:
                session.replace_active_components(
                    (a, b, identity) for (a, b), identity in current.items()
                )
            out("Component provider replaced")
        else:
            raise ValueError(
                "Usage: /component LOGICAL/COMPONENT | /component off LOGICAL/COMPONENT | /component replace LOGICAL/COMPONENT=PATH"
            )
    elif command == "/load":
        if len(args) != 2:
            raise ValueError("Usage: /load ID PATH")
        status = session.load_module(args[1], module_id=args[0])
        out(
            f"Loaded {status.module_id} ({status.tensor_payload_bytes:,} tensor payload bytes)"
        )
    elif command == "/module" and len(args) == 2 and args[0].lower() == "off":
        session.deactivate_module(args[1])
        out("Active composition: " + (", ".join(session.active_modules) or "none"))
    elif command == "/module" and args and args[0].lower() == "off":
        raise ValueError("Usage: /module off ID")
    elif command in {"/activate", "/module"}:
        if len(args) != 1:
            raise ValueError("Usage: /activate ID or /module ID")
        module_id = args[0]
        loaded_ids = {row.module_id for row in session.list_loaded_modules()}
        if module_id not in loaded_ids and discovery_report is not None:
            from bananamilkshakes.modules.qwen3_discovery import (
                module_selection_error,
            )

            matches = [
                item
                for item in discovery_report.by_id().get(module_id, ())
                if item.selectable
            ]
            if len(matches) != 1:
                raise ValueError(module_selection_error(discovery_report, module_id))
            candidate = matches[0]
            active = set(session.active_modules)
            statuses = {row.module_id: row for row in session.list_loaded_modules()}
            for parent_id, parent_fingerprint in candidate.parents:
                parent = statuses.get(parent_id)
                if (
                    parent_id not in active
                    or parent is None
                    or parent.fingerprint != parent_fingerprint
                ):
                    raise ValueError(
                        f"Module {module_id!r} requires exact active parent {parent_id!r}; activate it first"
                    )
            session.load_module(candidate.path, module_id=module_id)
            try:
                session.activate_module(module_id)
            except Exception:
                session.unload_module(module_id)
                raise
        else:
            session.activate_module(module_id)
        out("Active composition: " + ", ".join(session.active_modules))
    elif command == "/deactivate":
        if len(args) != 1:
            raise ValueError("Usage: /deactivate ID")
        session.deactivate_module(args[0])
        out("Active composition: " + (", ".join(session.active_modules) or "none"))
    elif command == "/unload":
        if len(args) != 1:
            raise ValueError("Usage: /unload ID")
        session.unload_module(args[0])
        out(f"Unloaded {args[0]}")
    elif command == "/composition":
        changed = session.replace_active_modules(args)
        out(
            ("Composition changed: " if changed else "Composition unchanged: ")
            + (", ".join(session.active_modules) or "none")
        )
    elif command == "/reset":
        if args:
            raise ValueError("Usage: /reset")
        session.reset()
        out("Conversation reset; modules remain loaded and active")
    elif command == "/stats":
        if args:
            raise ValueError("Usage: /stats")
        out(
            f"device={session.device} history_tokens={len(session.conversation_tokens)} context_limit={session.context_limit}"
        )
        out(
            f"composition_revision={session.composition_revision} cache_valid={session.cache_is_valid}"
        )
        out(
            f"loaded_payload_bytes={session.loaded_parameter_bytes} active_payload_bytes={session.active_parameter_bytes}"
        )
        if session.device.type == "cuda":
            out(
                f"allocator_allocated={torch.cuda.memory_allocated(session.device)} reserved={torch.cuda.memory_reserved(session.device)}"
            )
    else:
        raise ValueError(f"Unknown command: {command}; use /help")
    return False


def validate_args(parser: argparse.ArgumentParser, args) -> list[tuple[str, str]]:
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if args.context_size is not None and args.context_size < 1:
        parser.error("--context-size must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    try:
        modules = [parse_module_spec(value) for value in args.module]
        legacy = [
            parse_id_path(value, option="--legacy-module-id")
            for value in args.legacy_module_id
        ]
        resolved = [
            parse_id_path(value, option="--resolve-module")
            for value in args.resolve_module
        ]
        if len({name for name, _ in modules}) != len(modules):
            raise ValueError("initial module IDs must be unique")
        if len({name for name, _ in legacy}) != len(legacy):
            raise ValueError("--legacy-module-id IDs must be unique")
        if len({name for name, _ in resolved}) != len(resolved):
            raise ValueError("--resolve-module IDs must be unique")
        if len(set(args.activate)) != len(args.activate):
            raise ValueError("--activate IDs must be unique")
        discovery = args.discover_modules or args.module_ask
        if (args.select_module or args.select_component) and not args.discover_modules:
            raise ValueError(
                "--select-module and --select-component require --discover-modules"
            )
        if (legacy or resolved) and not discovery:
            raise ValueError(
                "--legacy-module-id and --resolve-module require discovery"
            )
        if discovery and (modules or args.activate):
            raise ValueError(
                "Discovery selection cannot be combined with --module or --activate"
            )
        if args.module_ask and (args.select_module or args.select_component):
            raise ValueError(
                "--module-ask cannot be combined with explicit startup selection"
            )
        if len(set(args.select_module)) != len(args.select_module):
            raise ValueError("--select-module IDs must be unique")
        if len(set(args.select_component)) != len(args.select_component):
            raise ValueError("--select-component selectors must be unique")
        return modules
    except (argparse.ArgumentTypeError, ValueError) as exc:
        parser.error(str(exc))


def select_startup_modules(
    session,
    args,
    *,
    input_fn=input,
    out=print,
    report=None,
    return_report=False,
) -> tuple[str, ...] | tuple[tuple[str, ...], object]:
    """Discover, validate, and load only the explicitly selected modules."""
    from bananamilkshakes.modules.qwen3_discovery import (
        DiscoveryReport,
        discover_qwen3_modules,
        resolve_format4_component,
        select_modules_interactively,
        validate_discovered_selection,
    )

    legacy_map = {
        Path(path).expanduser().resolve(): module_id
        for module_id, path in (
            parse_id_path(value, option="--legacy-module-id")
            for value in args.legacy_module_id
        )
    }
    resolutions = {
        module_id: Path(path).expanduser().resolve()
        for module_id, path in (
            parse_id_path(value, option="--resolve-module")
            for value in args.resolve_module
        )
    }
    if report is None:
        report = discover_qwen3_modules(
            args.model,
            session._model,
            legacy_id_map=legacy_map,
            resolved_duplicates=resolutions,
        )
    if args.module_ask:
        while True:
            ids = select_modules_interactively(report, input_fn=input_fn, out=out)
            try:
                module_ids = tuple(item for item in ids if "/" not in item)
                component_selectors = tuple(item for item in ids if "/" in item)
                selected = validate_discovered_selection(report, module_ids)
                selected_components = [
                    resolve_format4_component(report, selector)
                    for selector in component_selectors
                ]
                loaded = []
                loaded_components = []
                failing_id = None
                try:
                    for candidate in selected:
                        failing_id = candidate.module_id
                        session.load_module(
                            candidate.path, module_id=candidate.module_id
                        )
                        loaded.append(candidate.module_id)
                    failing_id = None
                    keys = []
                    for candidate in selected_components:
                        loaded_component = session._residency.load_format4_component(
                            candidate.path, candidate.component_id
                        )
                        loaded_components.append(loaded_component.key)
                        keys.append(loaded_component.key)
                    session.replace_active_composition(module_ids, keys)
                except (ValueError, RuntimeError, OSError) as exc:
                    for key in reversed(loaded_components):
                        session._residency.unload_format4_component(key)
                    for module_id in reversed(loaded):
                        session.unload_module(module_id)
                    report = DiscoveryReport(
                        report.root,
                        tuple(
                            replace(
                                candidate,
                                status="invalid_after_load",
                                reasons=(str(exc),),
                            )
                            if candidate.module_id in loaded
                            or candidate.module_id == failing_id
                            else candidate
                            for candidate in report.candidates
                        ),
                        report.issues,
                        report.format4_components,
                    )
                    out(f"Selected checkpoint failed full validation: {exc}")
                    continue
                return (ids, report) if return_report else ids
            except ValueError as exc:
                out(f"Invalid selection: {exc}")
    ids = tuple(args.select_module)
    selected = validate_discovered_selection(report, ids)
    component_rows = []
    for selector in args.select_component:
        spec, separator, path_text = selector.partition("=")
        logical_id, slash, component_id = spec.partition("/")
        if not slash or not logical_id or not component_id:
            raise ValueError("--select-component must be LOGICAL/COMPONENT[=PATH]")
        selected_path = Path(path_text).expanduser() if separator else None
        if selected_path is not None and not selected_path.is_absolute():
            selected_path = Path(args.model).expanduser().resolve() / selected_path
        if selected_path is not None:
            selected_path = selected_path.resolve()
        matches = [
            item
            for item in report.format4_components
            if item.logical_module_id == logical_id
            and item.component_id == component_id
            and (selected_path is None or item.path == selected_path)
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous format-4 component: {spec}")
        component_rows.append(matches[0])
    out(
        f"Discovered {len(report.candidates)} candidate(s); "
        f"{sum(candidate.selectable for candidate in report.candidates)} preliminary-compatible."
    )
    for issue in report.issues:
        out(f"Excluded {issue.path.name}: {issue.status}: {issue.message}")
    for candidate in report.candidates:
        if not candidate.selectable:
            out(
                f"Unavailable {candidate.module_id or candidate.suggested_id}: "
                f"{candidate.status}: {'; '.join(candidate.reasons)}"
            )
    loaded = []
    loaded_components = []
    try:
        for candidate in selected:
            session.load_module(candidate.path, module_id=candidate.module_id)
            loaded.append(candidate.module_id)
        keys = []
        for candidate in component_rows:
            item = session._residency.load_format4_component(
                candidate.path, candidate.component_id
            )
            loaded_components.append(item.key)
            keys.append(item.key)
        session.replace_active_composition(ids, keys)
    except Exception:
        for key in reversed(loaded_components):
            session._residency.unload_format4_component(key)
        for module_id in reversed(loaded):
            session.unload_module(module_id)
        raise
    return (ids, report) if return_report else ids


def interactive(
    session, args, *, input_fn=input, out=print, discovery_report=None
) -> None:
    from transformers.generation.streamers import TextStreamer

    tokenizer = session._tokenizer
    streamer = TextStreamer(
        tokenizer, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    options = {
        "max_new_tokens": args.max_new_tokens,
        "use_cache": bool(args.cached),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "on_token": lambda token_id: streamer.put(torch.tensor([token_id])),
    }
    if getattr(args, "no_thinking", False):
        options["enable_thinking"] = False
    if args.cached:
        out(
            "Warning: cached continuation is not qualified; using it by explicit request."
        )
    else:
        out("Execution mode: uncached full-history inference (qualified mode).")
    out(f"Foundation: {args.model}")
    out(f"Device: {session.device}")
    active_components = getattr(session, "active_components", ())
    active_labels = [
        f"{logical_id}/{component_id}"
        for logical_id, component_id, _ in active_components
    ]
    out(
        "Active modules: "
        + (", ".join((*session.active_modules, *active_labels)) or "none")
    )
    if discovery_report is not None:
        available_ids = {
            candidate.module_id
            for candidate in discovery_report.candidates
            if candidate.status in {"preliminary_compatible", "already_registered"}
        }
        available_ids.update(
            candidate.logical_module_id
            for candidate in discovery_report.format4_components
            if candidate.status == "preliminary_compatible"
        )
        available_ids.update(row.module_id for row in session.list_loaded_modules())
        rejected = (
            sum(
                candidate.status not in {"preliminary_compatible", "already_registered"}
                for candidate in discovery_report.candidates
            )
            + sum(
                candidate.status != "preliminary_compatible"
                for candidate in discovery_report.format4_components
            )
            + sum(issue.status != "unrelated" for issue in discovery_report.issues)
        )
        out(f"Available modules: {len(available_ids)}; rejected candidates: {rejected}")
    has_assistant_component = any(
        logical_id == "assistant"
        and session._residency.loaded_format4[
            (logical_id, component_id, identity)
        ].component["component_type"]
        == "qwen3.residual_swiglu_collection"
        for logical_id, component_id, identity in active_components
    )
    if "assistant" not in session.active_modules and not has_assistant_component:
        out(
            "Warning: no assistant module is active; conversational behavior is not guaranteed."
        )
    out("Type /help for commands.")
    while True:
        try:
            line = input_fn("you> ")
        except EOFError:
            out("")
            return
        except KeyboardInterrupt:
            out("\nExiting.")
            return
        if line.startswith("/"):
            try:
                if execute_command(
                    session, line, out=out, discovery_report=discovery_report
                ):
                    return
            except (ValueError, RuntimeError, OSError) as exc:
                out(f"Error: {exc}")
            continue
        if not line.strip():
            continue
        try:
            out("assistant> ")
            if session.conversation_tokens:
                session.continue_chat({"role": "user", "content": line}, **options)
            else:
                session.generate_chat([{"role": "user", "content": line}], **options)
            streamer.end()
            if len(session.conversation_tokens) >= session.context_limit:
                out(
                    "[model context limit reached; use /reset to start a new conversation]"
                )
        except KeyboardInterrupt:
            streamer.end()
            out("\nGeneration interrupted; committed tokens were preserved.")
        except (ValueError, RuntimeError, OSError) as exc:
            streamer.end()
            out(f"\nError: {exc}")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.module_ask and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("--module-ask requires an interactive stdin and stdout terminal")
    if args.model is None:
        parser.error("--model is required; provide a local Qwen3 model directory")
    modules = validate_args(parser, args)
    try:
        device = resolve_device(args.device)
        from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession

        with Qwen3InferenceSession.from_pretrained(
            args.model, device=device, context_size=args.context_size
        ) as session:
            if args.module_ask or args.discover_modules:
                try:
                    from bananamilkshakes.modules.qwen3_discovery import (
                        SelectionCancelled,
                    )

                    _selected, discovery_report = select_startup_modules(
                        session, args, return_report=True
                    )
                except SelectionCancelled as exc:
                    print(str(exc), file=sys.stderr)
                    return 0
            else:
                for module_id, path in modules:
                    session.load_module(path, module_id=module_id)
                for module_id in args.activate:
                    session.activate_module(module_id)
            if not (args.module_ask or args.discover_modules):
                from bananamilkshakes.modules.qwen3_discovery import (
                    discover_qwen3_modules,
                )

                registered = {
                    row.module_id: session._loaded[row.module_id].path
                    for row in session.list_loaded_modules()
                }
                discovery_report = discover_qwen3_modules(
                    args.model, session._model, registered_modules=registered
                )
            interactive(session, args, discovery_report=discovery_report)
    except KeyboardInterrupt:
        print("\nInterrupted; exiting.", file=sys.stderr)
        return 130
    except ImportError as exc:
        print(
            "Error: Qwen3 inference requires the project's optional [qwen] dependencies in this Python environment.",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
