"""Module entrypoint: `python -m src.mcp_server [--project <path>]`."""
from __future__ import annotations

import argparse
from pathlib import Path

from .server import run_stdio_server


def main() -> None:
    p = argparse.ArgumentParser(description="Protein Design MCP stdio server")
    p.add_argument("--project", type=Path, default=Path.cwd())
    args = p.parse_args()
    run_stdio_server(args.project.resolve())


if __name__ == "__main__":
    main()
