#!/usr/bin/env python3
"""Call the Diary MCP tools from a shell, without an MCP client.

The FastMCP server in ``mcp_server/mcp_server.py`` registers plain Python
functions as tools. With ``mcp`` 1.x the ``@mcp.tool()`` decorator returns the
original function, so this script imports the module and calls the function
directly. Only functions that are currently registered as tools can be called,
so a tool that is disabled in the server is disabled here too.

Usage (PY = a Python with requirements.txt installed; see scripts/README.md):
    $PY scripts/diary_cli.py list
    $PY scripts/diary_cli.py help search_full_text
    $PY scripts/diary_cli.py search_full_text '{"query": "burnout"}'
    $PY scripts/diary_cli.py get_raw_entry '{"target_dates": ["2026-02-15"]}'

Every tool returns a string, usually JSON. It is printed to stdout unchanged, and
without the output limit that MCP clients get (pass "max_chars" to set one).
All access is read-only.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Callable, get_type_hints

ToolFunc = Callable[..., str]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_server():
    """Import the MCP server module quietly and return it.

    The server logs its database connection and some dependencies emit
    warnings at import time. Both are silenced so that stdout carries only
    the tool output, which keeps it easy to pipe into a file or ``jq``.
    """
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from mcp_server import mcp_server as server
    except ModuleNotFoundError as exc:
        # mcp 2.x removed mcp.server.fastmcp, which the server is built on.
        sys.exit(
            f"Could not import the diary server ({exc}).\n"
            "It needs the 'mcp' package at a 1.x version (2.x removed FastMCP).\n"
            "Run this script with a Python that has the project requirements installed.\n"
            "See scripts/README.md, section 'Setup'."
        )
    return server


def _load_tools(server) -> tuple[dict[str, ToolFunc], dict[str, dict]]:
    """Map each registered tool name to its function and to its input schema."""
    tools = asyncio.run(server.mcp.list_tools())
    functions = {tool.name: getattr(server, tool.name) for tool in tools}
    return functions, {tool.name: tool.inputSchema for tool in tools}


def _signature(func: ToolFunc) -> str:
    """Format a signature without the Annotated[...] metadata meant for MCP clients."""
    plain_types = get_type_hints(func)
    signature = inspect.signature(func)
    parameters = [p.replace(annotation=plain_types[name]) for name, p in signature.parameters.items()]
    return str(signature.replace(parameters=parameters))


def _print_list(tools: dict[str, ToolFunc]) -> None:
    """Print one line per tool: name, signature and the docstring's first line."""
    for name, func in tools.items():
        summary = (inspect.getdoc(func) or "").splitlines()[0:1]
        print(f"{name}{_signature(func)}")
        if summary:
            print(f"    {summary[0]}")


def _print_help(name: str, func: ToolFunc, schema: dict) -> None:
    """Print a tool's signature, docstring and parameter descriptions."""
    print(f"{name}{_signature(func)}\n")
    print(inspect.getdoc(func))
    parameters = schema.get("properties", {})
    if parameters:
        print("\nARGS:")
    for parameter, details in parameters.items():
        choices = f" One of: {', '.join(details['enum'])}." if "enum" in details else ""
        print(f"  {parameter}: {details.get('description', '')}{choices}")


def main(argv: list[str]) -> int:
    """Parse the command line, run one tool and print its result."""
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0

    server = _load_server()
    tools, schemas = _load_tools(server)
    command = argv[0]

    if command == "list":
        _print_list(tools)
        return 0

    if command == "help":
        if len(argv) < 2 or argv[1] not in tools:
            print(f"Usage: help <tool>. Tools: {', '.join(tools)}", file=sys.stderr)
            return 2
        _print_help(argv[1], tools[argv[1]], schemas[argv[1]])
        return 0

    if command not in tools:
        print(f"Unknown tool '{command}'. Tools: {', '.join(tools)}", file=sys.stderr)
        return 2

    try:
        kwargs = json.loads(argv[1]) if len(argv) > 1 else {}
    except json.JSONDecodeError as exc:
        print(f"Arguments must be a JSON object: {exc}", file=sys.stderr)
        return 2
    if not isinstance(kwargs, dict):
        print("Arguments must be a JSON object, e.g. '{\"query\": \"sleep\"}'", file=sys.stderr)
        return 2

    # The output limit protects an agent's context. Shell output usually goes to a
    # file or a pipe, where a cut-off day would be missed by a later grep.
    if "max_chars" in schemas[command].get("properties", {}):
        kwargs.setdefault("max_chars", 0)

    try:
        result = tools[command](**kwargs)
    except TypeError as exc:
        # Wrong or missing argument names; show the signature to fix it quickly.
        print(f"{exc}\nSignature: {command}{_signature(tools[command])}", file=sys.stderr)
        return 2

    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
