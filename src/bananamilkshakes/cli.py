"""Unified command line for the supported local Qwen3 inference paths."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Setting:
    value: object
    source: str


DEFAULTS = {
    "server.enabled": False,
    "server.port": 8000,
    "server.host": "127.0.0.1",
    "inference.device": "auto",
    "inference.context_size": None,
    "sampling.temperature": 0.0,
    "sampling.top_p": 1.0,
    "server.max_active_sessions": 2,
    "server.max_batch_size": 1,
    "server.max_generation_tokens": 512,
    "modules.active": [],
    "modules.model_id": "qwen3-selected",
    "modules.paths": {},
    "modules.legacy_module_ids": {},
    "modules.resolved_modules": {},
}
ALLOWED = {
    "server": {
        "enabled",
        "port",
        "host",
        "max_active_sessions",
        "max_batch_size",
        "max_generation_tokens",
    },
    "inference": {"device", "context_size"},
    "sampling": {"temperature", "top_p"},
    "modules": {"active", "model_id", "paths", "legacy_module_ids", "resolved_modules"},
}


def _compact(argv: list[str]) -> list[str]:
    output = []
    patterns = (
        (r"--serve-(\d+)", "--serve", "--port"),
        (r"--np-(\d+)", "--slots", None),
        (r"--batch-(\d+)", "--batch-size", None),
        (r"--temp-([^ ]+)", "--temperature", None),
        (r"--topp-([^ ]+)", "--top-p", None),
    )
    for arg in argv:
        if arg in {"--fa", "--no-fa", "--topk"} or arg.startswith(
            ("--fa-", "--no-fa-", "--topk-")
        ):
            feature = "Flash Attention selection" if "fa" in arg else "top-k sampling"
            raise ValueError(f"{feature} is not supported by the current Qwen3 backend")
        context = re.fullmatch(r"--ctx-(\d+)([kK]?)", arg)
        if arg.startswith("--ctx-"):
            if not context:
                raise ValueError(
                    "Context option must use --ctx-N or --ctx-Nk (k = 1024)"
                )
            value = int(context.group(1)) * (1024 if context.group(2) else 1)
            output.extend(("--context-size", str(value)))
            continue
        if arg == "--modules-":
            output.extend(("--modules", ""))
            continue
        if arg.startswith("--modules-"):
            output.extend(("--modules", arg[len("--modules-") :]))
            continue
        matched = False
        for pattern, first, second in patterns:
            match = re.fullmatch(pattern, arg)
            if match:
                output.append(first)
                if second:
                    output.extend((second, match.group(1)))
                else:
                    output.append(match.group(1))
                matched = True
                break
        output.append(arg) if not matched else None
    return output


def _check_duplicates(argv: list[str]):
    repeatable = {"--legacy-module-id", "--resolve-module"}
    seen = set()
    for arg in argv:
        if not arg.startswith("--"):
            continue
        option = arg.partition("=")[0]
        if option in seen and option not in repeatable:
            raise ValueError(f"Duplicate option: {option}")
        seen.add(option)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bnnms-ie", description=__doc__)
    parser.add_argument("model", nargs="?", help="local model directory")
    parser.add_argument("--version", action="version", version="bnnms-ie 0.1.0a2")
    serve = parser.add_mutually_exclusive_group()
    serve.add_argument(
        "--serve", action="store_true", default=None, help="run HTTP server"
    )
    serve.add_argument("--no-serve", action="store_false", dest="serve", default=None)
    parser.add_argument("--port", type=int)
    parser.add_argument("--host")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", action="store_const", const="rocm", dest="device")
    device.add_argument("--cpu", action="store_const", const="cpu", dest="device")
    device.add_argument("--device", choices=("auto", "cpu", "rocm", "rocm:0"))
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--slots", type=int, help="maximum active server sessions")
    parser.add_argument(
        "--batch-size", type=int, help="maximum same-composition batch size"
    )
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    modules = parser.add_mutually_exclusive_group()
    modules.add_argument(
        "--modules",
        help="comma-separated exact discovered composition; empty selects foundation only",
    )
    modules.add_argument("--module-ask", action="store_true")
    parser.add_argument(
        "--components",
        help="comma-separated exact format-4 selectors LOGICAL/COMPONENT; use --module-ask for interactive selection",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="disable thinking mode in chat templates (passes enable_thinking=False)",
    )
    parser.add_argument(
        "--legacy-module-id", action="append", default=[], metavar="ID=PATH"
    )
    parser.add_argument(
        "--resolve-module", action="append", default=[], metavar="ID=PATH"
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no-config", action="store_true")
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("--save-config", action="store_true")
    parser.add_argument(
        "--allow-public",
        action="store_true",
        help="authorize a non-loopback server bind; an API key is still required",
    )
    return parser


def _read_config(path: Path, ignore: bool) -> dict:
    if ignore or not path.exists():
        return {}
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Cannot read model configuration {path}: {exc}") from exc
    if not isinstance(raw, dict) or set(raw) - ALLOWED.keys():
        raise ValueError(
            f"Unknown configuration sections: {sorted(set(raw) - ALLOWED.keys()) if isinstance(raw, dict) else 'root must be a table'}"
        )
    for section, values in raw.items():
        if not isinstance(values, dict) or set(values) - ALLOWED[section]:
            unknown = (
                set(values) - ALLOWED[section]
                if isinstance(values, dict)
                else {"<section must be a table>"}
            )
            raise ValueError(f"Unknown settings in [{section}]: {sorted(unknown)}")
    return raw


def _local_path(root: Path, value: str, setting: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        raise ValueError(f"{setting} paths must be relative to the model directory")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{setting} path escapes the model directory")
    return str(resolved)


def _effective(raw: dict, args) -> dict[str, Setting]:
    values = {
        key: Setting(value, "built-in default") for key, value in DEFAULTS.items()
    }
    for section, row in raw.items():
        for name, value in row.items():
            key = f"{section}.{name}"
            if key == "modules.paths":
                if not isinstance(value, dict) or any(
                    not isinstance(k, str) or not isinstance(v, str)
                    for k, v in value.items()
                ):
                    raise ValueError(
                        "[modules].paths must map module IDs to path strings"
                    )
                value = {
                    key: _local_path(args.model, path, "[modules].paths")
                    for key, path in value.items()
                }
            values[key] = Setting(value, "model configuration")
    name = "legacy_module_ids"
    value = values[f"modules.{name}"].value
    if not isinstance(value, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(f"[modules].{name} must be a string-to-string table")
    values[f"modules.{name}"] = Setting(
        {
            _local_path(args.model, key, "[modules].legacy_module_ids"): module_id
            for key, module_id in value.items()
        },
        values[f"modules.{name}"].source,
    )
    for name in ("resolved_modules",):
        value = values[f"modules.{name}"].value
        if not isinstance(value, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()
        ):
            raise ValueError(f"[modules].{name} must be a string-to-string table")
        values[f"modules.{name}"] = Setting(
            {
                key: _local_path(args.model, path, "[modules].resolved_modules")
                for key, path in value.items()
            },
            values[f"modules.{name}"].source,
        )

    def override(key, value):
        if value is not None:
            values[key] = Setting(value, "command line")

    override("server.enabled", args.serve)
    override("server.port", args.port)
    override("server.host", args.host)
    override("inference.device", args.device)
    override("inference.context_size", args.context_size)
    override("sampling.temperature", args.temperature)
    override("sampling.top_p", args.top_p)
    override("server.max_active_sessions", args.slots)
    override("server.max_batch_size", args.batch_size)
    override("server.max_generation_tokens", args.max_new_tokens)
    if args.modules is not None:
        ids = [] if args.modules == "" else args.modules.split(",")
        if any(not item for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("--modules requires unique comma-separated module IDs")
        values["modules.active"] = Setting(ids, "command line")
    active = values["modules.active"].value
    if (
        not isinstance(active, list)
        or any(not isinstance(item, str) or not item for item in active)
        or len(set(active)) != len(active)
    ):
        raise ValueError("[modules].active must contain unique nonempty module IDs")
    for key in (
        "server.port",
        "server.max_active_sessions",
        "server.max_batch_size",
        "server.max_generation_tokens",
    ):
        value = values[key].value
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if values["server.port"].value > 65535:
        raise ValueError("server.port must be between 1 and 65535")
    if (
        values["server.max_batch_size"].value
        > values["server.max_active_sessions"].value
    ):
        raise ValueError(
            "max_batch_size cannot exceed max_active_sessions; session capacity is separate from batching"
        )
    if not isinstance(values["server.enabled"].value, bool):
        raise TypeError("server.enabled must be a boolean")
    if (
        not isinstance(values["server.host"].value, str)
        or not values["server.host"].value
    ):
        raise ValueError("server.host must be a nonempty string")
    if (
        not isinstance(values["modules.model_id"].value, str)
        or not values["modules.model_id"].value
    ):
        raise ValueError("modules.model_id must be a nonempty string")
    temp, top_p = values["sampling.temperature"].value, values["sampling.top_p"].value
    if (
        isinstance(temp, bool)
        or not isinstance(temp, (int, float))
        or not math.isfinite(temp)
        or not 0 <= temp <= 2
    ):
        raise ValueError("sampling.temperature must be between 0 and 2")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError("sampling.top_p must be in (0, 1]")
    device = values["inference.device"].value
    if device not in {"auto", "cpu", "rocm", "rocm:0"}:
        raise ValueError("inference.device must be auto, cpu, rocm, or rocm:0")
    context_size = values["inference.context_size"].value
    if context_size is not None and (type(context_size) is not int or context_size < 1):
        raise ValueError("inference.context_size must be a positive integer")
    return values


def _device(value: str) -> str:
    import torch

    if value == "cpu":
        return "cpu"
    if value == "auto":
        value = (
            "rocm"
            if torch.version.hip is not None and torch.cuda.is_available()
            else "cpu"
        )
    if value.startswith("rocm"):
        if torch.version.hip is None or not torch.cuda.is_available():
            raise ValueError(
                "ROCm GPU requested but unavailable; use --cpu or install a ROCm-enabled PyTorch build"
            )
        index = 0 if value == "rocm" else int(value.partition(":")[2])
        if index >= torch.cuda.device_count():
            raise ValueError(f"Requested ROCm device index {index} is unavailable")
        return f"cuda:{index}"
    return value


def _validate_model(model: Path):
    config_path = model / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Model directory has no config.json: {model}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot read model architecture from {config_path}: {exc}"
        ) from exc
    if config.get("model_type") == "bitnet":
        raise ValueError(
            "Detected BitNet; unified bnnms-ie currently supports Qwen3. Use scripts/run_bitnet.py for BitNet-specific execution options."
        )
    if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in str(
        config.get("architectures", [])
    ):
        raise ValueError(
            f"Unsupported or ambiguous model architecture in {config_path}; expected Qwen3ForCausalLM"
        )
    context_limit = config.get("max_position_embeddings")
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError(
            f"Qwen3 config has no valid max_position_embeddings: {config_path}"
        )
    return context_limit


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _save(path: Path, values: dict[str, Setting], *, replace_existing: bool = True):
    sections = {name: {} for name in ALLOWED}
    for dotted, setting in values.items():
        section, name = dotted.split(".", 1)
        value = setting.value
        if value is None:
            continue
        if dotted == "modules.paths":
            value = {
                key: os.path.relpath(item, path.parent) for key, item in value.items()
            }
        elif dotted == "modules.legacy_module_ids":
            value = {
                os.path.relpath(module_path, path.parent): module_id
                for module_path, module_id in value.items()
            }
        elif dotted == "modules.resolved_modules":
            value = {
                module_id: os.path.relpath(module_path, path.parent)
                for module_id, module_path in value.items()
            }
        sections[section][name] = value
    lines = []
    for section, row in sections.items():
        lines.append(f"[{section}]")
        for name, value in row.items():
            if isinstance(value, bool):
                encoded = "true" if value else "false"
            elif isinstance(value, str):
                encoded = _toml_string(value)
            elif isinstance(value, list):
                encoded = "[" + ", ".join(_toml_string(item) for item in value) + "]"
            elif isinstance(value, dict):
                encoded = (
                    "{ "
                    + ", ".join(
                        f"{_toml_string(k)} = {_toml_string(v)}"
                        for k, v in value.items()
                    )
                    + " }"
                )
            else:
                encoded = str(value)
            lines.append(f"{name} = {encoded}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".bnnms-ie-", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("\n".join(lines))
            stream.flush()
            os.fsync(stream.fileno())
        if replace_existing:
            os.replace(temp_name, path)
        else:
            try:
                os.link(temp_name, path)
            except FileExistsError:
                return False
        return True
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _print(values: dict[str, Setting]):
    for key, setting in values.items():
        print(f"{key} = {setting.value!r}  [{setting.source}]")


def _run_chat(model: Path, values, args) -> int:
    from . import qwen3_cli

    active = values["modules.active"].value
    components = [] if args.components is None else args.components.split(",")
    if any(not item for item in components) or len(set(components)) != len(components):
        raise ValueError(
            "--components requires unique comma-separated LOGICAL/COMPONENT selectors"
        )
    paths = values["modules.paths"].value
    argv = [
        "--model",
        str(model),
        "--device",
        _device(values["inference.device"].value),
        "--temperature",
        str(values["sampling.temperature"].value),
        "--top-p",
        str(values["sampling.top_p"].value),
        "--context-size",
        str(values["inference.context_size"].value),
        "--max-new-tokens",
        str(values["server.max_generation_tokens"].value),
    ]
    if args.module_ask and paths:
        raise ValueError(
            "--module-ask cannot be combined with configured [modules].paths"
        )
    if args.no_thinking:
        argv.append("--no-thinking")
    if args.module_ask and args.components is not None:
        raise ValueError("--module-ask and --components are mutually exclusive")
    if components and active and all(module_id in paths for module_id in active):
        raise ValueError(
            "Format-4 component discovery cannot be combined with explicit [modules].paths startup"
        )
    if args.module_ask:
        argv.append("--module-ask")
    elif active:
        if all(module_id in paths for module_id in active):
            for module_id in active:
                argv.extend(("--module", f"{module_id}={paths[module_id]}"))
                argv.extend(("--activate", module_id))
        elif paths:
            raise ValueError(
                "Configured discovered modules cannot be mixed with [modules].paths; select one source type"
            )
        else:
            argv.append("--discover-modules")
            for module_id in active:
                argv.extend(("--select-module", module_id))
            for selector in components:
                argv.extend(("--select-component", selector))
    elif (
        args.modules is not None
        or values["modules.active"].source == "command line"
        or args.components is not None
    ):
        argv.append("--discover-modules")
        for selector in components:
            argv.extend(("--select-component", selector))
    legacy_map = {
        module_id: path
        for path, module_id in values["modules.legacy_module_ids"].value.items()
    }
    for mapping in args.legacy_module_id:
        module_id, sep, path = mapping.partition("=")
        if not sep or not module_id or not path:
            raise ValueError("--legacy-module-id must be ID=PATH")
        legacy_map[module_id] = (
            str((model / path).resolve())
            if not Path(path).expanduser().is_absolute()
            else str(Path(path).expanduser().resolve())
        )
    for module_id, path in legacy_map.items():
        argv.extend(("--legacy-module-id", f"{module_id}={path}"))
    resolved_map = dict(values["modules.resolved_modules"].value)
    for mapping in args.resolve_module:
        module_id, sep, path = mapping.partition("=")
        if not sep or not module_id or not path:
            raise ValueError("--resolve-module must be ID=PATH")
        resolved_map[module_id] = (
            str((model / path).resolve())
            if not Path(path).expanduser().is_absolute()
            else str(Path(path).expanduser().resolve())
        )
    for module_id, path in resolved_map.items():
        argv.extend(("--resolve-module", f"{module_id}={path}"))
    return qwen3_cli.main(argv)


def _run_server(model: Path, values, args) -> int:
    import ipaddress

    from .serving.qwen3_server import (
        Qwen3ServingConfig,
        VirtualModel,
        load_server,
        require_remote_auth,
    )

    host = values["server.host"].value
    try:
        loopback = ipaddress.ip_address(host).is_loopback or host.lower() == "localhost"
    except ValueError:
        loopback = False
    api_key = os.environ.get("BNNMS_API_KEY")
    if not loopback and not args.allow_public:
        raise ValueError("Non-loopback binding requires --allow-public at runtime")
    if not loopback and not api_key:
        raise ValueError("Non-loopback binding requires BNNMS_API_KEY")
    modules = values["modules.paths"].value
    legacy_module_ids = dict(values["modules.legacy_module_ids"].value)
    for mapping in args.legacy_module_id:
        module_id, separator, path = mapping.partition("=")
        if not separator or not module_id or not path:
            raise ValueError("--legacy-module-id must be ID=PATH")
        resolved = (
            Path(path).expanduser().resolve()
            if Path(path).expanduser().is_absolute()
            else (model / path).resolve()
        )
        legacy_module_ids[str(resolved)] = module_id
    resolved_modules = dict(values["modules.resolved_modules"].value)
    for mapping in args.resolve_module:
        module_id, separator, path = mapping.partition("=")
        if not separator or not module_id or not path:
            raise ValueError("--resolve-module must be ID=PATH")
        resolved_modules[module_id] = str(
            Path(path).expanduser().resolve()
            if Path(path).expanduser().is_absolute()
            else (model / path).resolve()
        )
    active = tuple(values["modules.active"].value)
    selected_components = (
        () if args.components is None else tuple(args.components.split(","))
    )
    if any(not item for item in selected_components) or len(
        set(selected_components)
    ) != len(selected_components):
        raise ValueError(
            "--components requires unique comma-separated LOGICAL/COMPONENT selectors"
        )
    if args.module_ask and selected_components:
        raise ValueError("--module-ask and --components are mutually exclusive")
    if args.no_thinking:
        raise ValueError(
            "--no-thinking applies to interactive chat; use chat_template_kwargs.enable_thinking=false on server requests"
        )
    if selected_components and active and modules:
        raise ValueError(
            "Format-4 component discovery cannot be combined with explicit [modules].paths startup"
        )
    if active and modules and not set(active) <= modules.keys():
        raise ValueError(
            "Server [modules].active must all have trusted [modules].paths entries or use directory discovery"
        )
    discover = (
        args.module_ask or bool(selected_components) or (bool(active) and not modules)
    )
    selected = () if args.module_ask else (active if discover else ())
    models = [VirtualModel("qwen3-base")]
    startup_id = values["modules.model_id"].value
    if active and modules and not discover:
        models.append(VirtualModel(startup_id, active))
    elif not active and not args.module_ask:
        startup_id = "qwen3-selected"
    config = Qwen3ServingConfig(
        foundation_path=model,
        modules=modules,
        models=tuple(models),
        device=_device(values["inference.device"].value),
        context_size=values["inference.context_size"].value,
        host=host,
        port=values["server.port"].value,
        max_active_sessions=values["server.max_active_sessions"].value,
        max_batch_size=values["server.max_batch_size"].value,
        default_temperature=values["sampling.temperature"].value,
        default_top_p=values["sampling.top_p"].value,
        max_generation_tokens=values["server.max_generation_tokens"].value,
        discover_modules=discover,
        selected_modules=selected,
        selected_components=selected_components,
        startup_model_id=startup_id,
        module_ask=args.module_ask,
        legacy_module_ids=legacy_module_ids,
        resolved_modules=resolved_modules,
        api_key=api_key,
        admin_api_key=os.environ.get("BNNMS_ADMIN_API_KEY"),
    )
    require_remote_auth(host, config.api_key, args.allow_public)
    app = load_server(config)
    import uvicorn

    print(f"Serving on http://{host}:{config.port}; uncached execution", flush=True)
    uvicorn.run(
        app,
        host=host,
        port=config.port,
        log_level="debug" if args.verbose else "warning",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        compact_args = _compact(list(sys.argv[1:] if argv is None else argv))
        _check_duplicates(compact_args)
        args = parser.parse_args(compact_args)
        if not args.model:
            parser.error("a model directory is required")
        model = Path(args.model).expanduser().resolve()
        args.model = model
        config_path = model / "bnnms-ie.toml"
        raw = _read_config(config_path, args.no_config)
        values = _effective(raw, args)
        if args.verbose:
            import logging

            logging.basicConfig(level=logging.DEBUG)
        native_context = _validate_model(model)
        context_size = values["inference.context_size"].value
        if context_size is not None and context_size > native_context:
            raise ValueError(
                f"Requested context size {context_size} exceeds the model's native limit ({native_context}); context extension is not supported"
            )
        if context_size is None:
            values["inference.context_size"] = Setting(
                native_context, "built-in default (model native limit)"
            )
        if args.show_config:
            _print(values)
            return 0
        if args.save_config:
            _save(config_path, values)
        elif not args.no_config and not config_path.exists():
            defaults = {
                key: Setting(value, "built-in default")
                for key, value in DEFAULTS.items()
            }
            defaults["inference.context_size"] = Setting(
                native_context, "built-in default (model native limit)"
            )
            try:
                _save(config_path, defaults, replace_existing=False)
            except OSError as exc:
                print(
                    f"bnnms-ie: warning: could not initialize {config_path}; continuing with in-memory defaults: {exc}",
                    file=sys.stderr,
                )
        if args.module_ask and args.modules is not None:
            raise ValueError("--module-ask and --modules are mutually exclusive")
        if args.module_ask and values["modules.paths"].value:
            raise ValueError(
                "--module-ask cannot be combined with configured [modules].paths"
            )
        if (
            (args.legacy_module_id or args.resolve_module)
            and not args.module_ask
            and args.modules is None
            and not values["modules.active"].value
        ):
            raise ValueError(
                "Legacy mappings and duplicate resolutions require module discovery or selection"
            )
        return (
            _run_server(model, values, args)
            if values["server.enabled"].value
            else _run_chat(model, values, args)
        )
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"bnnms-ie: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
