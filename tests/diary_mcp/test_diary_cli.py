"""
tests/diary_mcp/test_diary_cli.py
=================================
Tests for scripts/diary_cli.py, the shell entry point that calls the MCP tool
functions directly. These cases never touch the database: they cover tool
discovery, help output and argument validation only.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLI = PROJECT_ROOT / "scripts" / "diary_cli.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the CLI with the current interpreter and capture its output."""
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_list_shows_registered_tools() -> None:
    result = run_cli("list")
    assert result.returncode == 0
    for name in ("search_full_text", "get_summary", "get_raw_entry", "list_entities"):
        assert name in result.stdout


def test_disabled_tool_is_refused() -> None:
    # scan_scalar_metrics exists in the module but is not registered as a tool.
    result = run_cli("scan_scalar_metrics")
    assert result.returncode == 2
    assert "Unknown tool" in result.stderr


def test_help_prints_docstring() -> None:
    result = run_cli("help", "search_full_text")
    assert result.returncode == 0
    assert "search_full_text(query" in result.stdout
    assert "WHEN TO USE" in result.stdout
    # Parameter help comes from the MCP schema and must not show its internals.
    assert "context_chars: Characters shown" in result.stdout
    assert "Annotated" not in result.stdout and "FieldInfo" not in result.stdout


def test_output_limit_is_lifted_unless_requested(monkeypatch, capsys) -> None:
    monkeypatch.syspath_prepend(str(CLI.parent))
    import diary_cli

    received: list[int] = []

    def get_raw_entry(target_dates: list[str], max_chars: int = 90_000) -> str:
        received.append(max_chars)
        return "[]"

    schemas = {"get_raw_entry": {"properties": {"target_dates": {}, "max_chars": {}}}}
    monkeypatch.setattr(diary_cli, "_load_server", lambda: None)
    monkeypatch.setattr(diary_cli, "_load_tools", lambda server: ({"get_raw_entry": get_raw_entry}, schemas))
    diary_cli.main(["get_raw_entry", '{"target_dates": ["2026-02-15"]}'])
    diary_cli.main(["get_raw_entry", '{"target_dates": ["2026-02-15"], "max_chars": 5000}'])
    assert received == [0, 5000]
    assert capsys.readouterr().out == "[]\n[]\n"


def test_arguments_must_be_a_json_object() -> None:
    result = run_cli("get_summary", '["year"]')
    assert result.returncode == 2
    assert "JSON object" in result.stderr


def test_wrong_argument_name_shows_signature() -> None:
    result = run_cli("search_full_text", '{"q": "sleep"}')
    assert result.returncode == 2
    assert "Signature: search_full_text(" in result.stderr
