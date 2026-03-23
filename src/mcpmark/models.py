"""Data models for suite configuration and task definitions."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SuiteConfig:
    name: str
    description: str
    mcp_command: str
    mcp_args: list[str] = field(default_factory=list)
    mcp_env: dict[str, str] = field(default_factory=dict)
    tool_pattern: str = ""
    tool_instruction: str = ""


@dataclass
class Task:
    id: str
    input: str
    target: str
    category: str = ""
    difficulty: str = ""
    must_contain: list[str] = field(default_factory=list)
    must_contain_any: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: str
    category: str
    difficulty: str
    passed: bool
    score: dict = field(default_factory=dict)
    judge_score: dict | None = None
    path_verification: dict = field(default_factory=dict)
    result_text: str = ""
    elapsed_seconds: float = 0.0
    num_turns: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
