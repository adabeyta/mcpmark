"""Suite discovery — scans subpackages for suite.yaml files."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import yaml

from mcpmark.models import SuiteConfig, Task


def discover_suites() -> dict[str, Path]:
    """Return available suite names mapped to their directory paths."""
    suites_dir = Path(files("mcpmark.suites").__str__())
    found = {}
    for child in suites_dir.iterdir():
        if child.is_dir() and (child / "suite.yaml").exists():
            found[child.name] = child
    return found


def load_suite(name: str) -> tuple[SuiteConfig, list[Task]]:
    """Load a suite's config and dataset by name."""
    suites = discover_suites()
    if name not in suites:
        available = ", ".join(sorted(suites.keys()))
        raise ValueError(f"Suite '{name}' not found. Available: {available}")

    suite_dir = suites[name]

    with open(suite_dir / "suite.yaml") as f:
        raw = yaml.safe_load(f)

    mcp = raw.get("mcp", {})
    config = SuiteConfig(
        name=raw["name"],
        description=raw.get("description", ""),
        mcp_command=mcp.get("command", ""),
        mcp_args=mcp.get("args", []),
        mcp_env=mcp.get("env", {}),
        tool_pattern=raw.get("tool_pattern", ""),
        tool_instruction=raw.get("tool_instruction", ""),
    )

    with open(suite_dir / "dataset.json") as f:
        raw_tasks = json.load(f)

    tasks = [
        Task(
            id=t["id"],
            input=t["input"],
            target=t["target"],
            category=t.get("category", ""),
            difficulty=t.get("difficulty", ""),
            must_contain=t.get("must_contain", []),
            must_contain_any=t.get("must_contain_any", []),
        )
        for t in raw_tasks
    ]

    return config, tasks
