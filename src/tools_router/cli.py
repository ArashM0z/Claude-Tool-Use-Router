"""CLI: dump a registry to provider-specific JSON for offline inspection."""
from __future__ import annotations

import argparse
import importlib
import json
import sys

from tools_router.registry import ToolRegistry


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", required=True,
                   help="dotted path returning a ToolRegistry, e.g. 'mypkg.tools:registry'")
    p.add_argument("--provider", choices=("anthropic", "openai", "bedrock"),
                   default="anthropic")
    args = p.parse_args(argv)

    module_name, _, attr = args.registry.partition(":")
    if not attr:
        raise SystemExit("registry must be 'module:attr'")
    module = importlib.import_module(module_name)
    registry: ToolRegistry = getattr(module, attr)
    json.dump(registry.export(args.provider), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0
