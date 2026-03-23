"""CLI entry point for mcpmark."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from mcpmark.compare import print_comparison, print_summary
from mcpmark.runner import run_condition, save_results
from mcpmark.suites import discover_suites, load_suite


def _resolve_env(value: str) -> str:
    """Resolve ${VAR} placeholders in strings."""
    if value.startswith("${") and value.endswith("}"):
        var = value[2:-1]
        return os.environ.get(var, "")
    return value


def _write_mcp_config(config, suite_dir: Path) -> Path:
    """Generate an MCP config JSON file from suite config."""
    mcp_data = {
        "mcpServers": {
            config.name: {
                "command": config.mcp_command,
                "args": [_resolve_env(a) for a in config.mcp_args],
                "env": {k: _resolve_env(v) for k, v in config.mcp_env.items()},
            }
        }
    }
    path = suite_dir / ".mcp_config.json"
    with open(path, "w") as f:
        json.dump(mcp_data, f, indent=2)
    return path


def _write_empty_mcp_config(suite_dir: Path) -> Path:
    """Generate an empty MCP config for baseline runs."""
    path = suite_dir / ".empty_mcp.json"
    with open(path, "w") as f:
        json.dump({"mcpServers": {}}, f)
    return path


def cmd_run(args: argparse.Namespace) -> None:
    """Run a benchmark suite."""
    try:
        subprocess.run(["claude", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: 'claude' CLI not found.")
        sys.exit(1)

    config, tasks = load_suite(args.suite)
    suite_dir = Path(__file__).parent / "suites" / args.suite

    task_dicts = [asdict(t) for t in tasks]
    if args.tasks:
        task_dicts = [t for t in task_dicts if t["id"] in args.tasks]
        if not task_dicts:
            print(f"ERROR: No tasks matched: {args.tasks}")
            sys.exit(1)

    mcp_config = _write_mcp_config(config, suite_dir)
    empty_config = _write_empty_mcp_config(suite_dir)
    source_root = _resolve_env(
        config.mcp_env.get("PYTORCH_SOURCE", os.environ.get("PYTORCH_SOURCE", ""))
    ) or os.environ.get("PYTORCH_SOURCE", "")

    output_dir = Path(args.output_dir) / config.name

    with_data = None
    without_data = None

    if args.condition in ("without", "both"):
        without_data = run_condition(
            task_dicts,
            "without",
            empty_mcp_config=str(empty_config),
            source_root=source_root,
            model=args.model,
            max_turns=args.max_turns,
        )
        print_summary(without_data)
        save_results(without_data, output_dir, "without")

    if args.condition in ("with", "both"):
        with_data = run_condition(
            task_dicts,
            "with",
            mcp_config=str(mcp_config),
            empty_mcp_config=str(empty_config),
            tool_pattern=config.tool_pattern,
            tool_instruction=config.tool_instruction,
            source_root=source_root,
            model=args.model,
            max_turns=args.max_turns,
        )
        print_summary(with_data)
        save_results(with_data, output_dir, "with")

    if with_data and without_data:
        print_comparison(with_data, without_data)


def cmd_list(args: argparse.Namespace) -> None:
    """List available benchmark suites."""
    suites = discover_suites()
    if not suites:
        print("No suites found.")
        return
    for name, _path in sorted(suites.items()):
        print(f"  {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcpmark",
        description="Benchmark framework for MCP servers",
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run a benchmark suite")
    run_p.add_argument("suite", help="Suite name (e.g. 'torchtalk')")
    run_p.add_argument(
        "--condition", choices=["with", "without", "both"], default="both"
    )
    run_p.add_argument("--model", default="claude-sonnet-4-6")
    run_p.add_argument("--max-turns", type=int, default=20)
    run_p.add_argument("--tasks", nargs="*")
    run_p.add_argument("--output-dir", default="./results")

    sub.add_parser("list", help="List available suites")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "list":
        cmd_list(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
