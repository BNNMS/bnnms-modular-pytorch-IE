"""Serve registered modular Qwen3 compositions over a local OpenAI-compatible API."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="server TOML configuration")
    parser.add_argument("--host", help="overrides the configured bind address")
    parser.add_argument("--port", type=int, help="overrides the configured port")
    discovery = parser.add_mutually_exclusive_group()
    discovery.add_argument(
        "--module-ask",
        action="store_true",
        help="discover and select a startup composition interactively",
    )
    discovery.add_argument(
        "--discover-modules",
        action="store_true",
        help="enable startup module discovery",
    )
    parser.add_argument("--select-module", action="append", default=[], metavar="ID")
    parser.add_argument(
        "--legacy-module-id", action="append", default=[], metavar="ID=PATH"
    )
    parser.add_argument(
        "--resolve-module", action="append", default=[], metavar="ID=PATH"
    )
    parser.add_argument(
        "--unsafe-no-auth-remote",
        action="store_true",
        help="allow non-loopback binding without a bearer token",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.select_module and not args.discover_modules:
        parser.error("--select-module requires --discover-modules")
    if (args.legacy_module_id or args.resolve_module) and not (
        args.discover_modules or args.module_ask
    ):
        parser.error("--legacy-module-id and --resolve-module require discovery")
    if args.module_ask and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("--module-ask requires an interactive stdin and stdout terminal")

    def parse_mapping(value: str, option: str) -> tuple[str, str]:
        module_id, separator, path = value.partition("=")
        if not separator or not module_id or not path:
            parser.error(f"{option} must be ID=PATH")
        return module_id, path

    try:
        from bananamilkshakes.modules.qwen3_discovery import SelectionCancelled
        from bananamilkshakes.serving.qwen3_server import (
            load_config,
            load_server,
            require_remote_auth,
        )

        config = load_config(args.config)
        if args.module_ask or args.discover_modules:
            legacy = dict(config.legacy_module_ids)
            legacy.update(
                {
                    path: module_id
                    for module_id, path in (
                        parse_mapping(value, "--legacy-module-id")
                        for value in args.legacy_module_id
                    )
                }
            )
            resolved = dict(config.resolved_modules)
            resolved.update(
                {
                    module_id: path
                    for module_id, path in (
                        parse_mapping(value, "--resolve-module")
                        for value in args.resolve_module
                    )
                }
            )
            config = replace(
                config,
                discover_modules=True,
                selected_modules=tuple(args.select_module)
                if args.discover_modules
                else (),
                module_ask=args.module_ask,
                legacy_module_ids=legacy,
                resolved_modules=resolved,
            )
        host = args.host or config.host
        port = args.port if args.port is not None else config.port
        if not 1 <= port <= 65535:
            parser.error("--port must be between 1 and 65535")
        require_remote_auth(host, config.api_key, args.unsafe_no_auth_remote)
        app = load_server(config)
        import uvicorn

        print(
            f"Serving {len(config.models)} virtual model(s) on http://{host}:{port}; "
            "one worker, uncached execution",
            flush=True,
        )
        uvicorn.run(app, host=host, port=port, log_level="warning")
    except SelectionCancelled as exc:
        print(str(exc), file=sys.stderr)
        return 0
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
