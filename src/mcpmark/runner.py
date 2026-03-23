"""Core benchmark runner — executes tasks via claude CLI."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from mcpmark.scorer import llm_judge, score_task, verify_file_paths


def run_claude(
    prompt: str,
    *,
    mcp_config: str | Path | None = None,
    empty_mcp_config: str | Path = "",
    tool_pattern: str = "",
    tool_instruction: str = "",
    model: str = "claude-sonnet-4-6",
    max_turns: int = 20,
) -> dict:
    """Run a single prompt through claude CLI."""
    if mcp_config and tool_instruction:
        full_prompt = f"{prompt}\n\n[Instruction: {tool_instruction}]"
    else:
        full_prompt = prompt

    cmd = [
        "claude",
        "-p",
        full_prompt,
        "--output-format",
        "json",
        "--model",
        model,
        "--max-turns",
        str(max_turns),
        "--verbose",
    ]

    if mcp_config:
        cmd.extend(["--mcp-config", str(mcp_config), "--strict-mcp-config"])
        if tool_pattern:
            cmd.extend(["--allowedTools", tool_pattern])
    elif empty_mcp_config:
        cmd.extend(
            [
                "--mcp-config",
                str(empty_mcp_config),
                "--strict-mcp-config",
            ]
        )

    start = time.monotonic()

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        elapsed = time.monotonic() - start

        output = {}
        if result.stdout.strip():
            try:
                parsed = json.loads(result.stdout)
                output = parsed[-1] if isinstance(parsed, list) else parsed
            except json.JSONDecodeError:
                output = {"result": result.stdout, "parse_error": True}
        else:
            output = {"result": "", "error": result.stderr}

        usage = output.get("usage", {})
        return {
            "result_text": output.get("result", ""),
            "session_id": output.get("session_id", ""),
            "cost_usd": output.get("total_cost_usd", 0),
            "duration_api_ms": output.get("duration_api_ms", 0),
            "num_turns": output.get("num_turns", 0),
            "is_error": output.get("is_error", False),
            "input_tokens": (
                usage.get("input_tokens", 0)
                + usage.get("cache_read_input_tokens", 0)
                + usage.get("cache_creation_input_tokens", 0)
            ),
            "output_tokens": usage.get("output_tokens", 0),
            "elapsed_seconds": elapsed,
            "returncode": result.returncode,
        }

    except subprocess.TimeoutExpired:
        return {
            "result_text": "",
            "error": "timeout",
            "elapsed_seconds": 300,
            "returncode": -1,
        }


def run_condition(
    dataset: list[dict],
    condition: str,
    *,
    mcp_config: str | Path | None = None,
    empty_mcp_config: str | Path = "",
    tool_pattern: str = "",
    tool_instruction: str = "",
    source_root: str = "",
    model: str = "claude-sonnet-4-6",
    max_turns: int = 20,
) -> dict:
    """Run all tasks for one condition."""
    use_mcp = condition == "with"
    results = []

    label = "WITH tools" if use_mcp else "WITHOUT tools (baseline)"
    print(f"\n{'=' * 60}")
    print(f"  Condition: {label}")
    print(f"  Model:     {model}")
    print(f"  Tasks:     {len(dataset)}")
    print(f"{'=' * 60}\n")

    for i, task in enumerate(dataset):
        task_id = task["id"]
        print(f"  [{i + 1}/{len(dataset)}] {task_id:<30s}", end="", flush=True)

        result = run_claude(
            prompt=task["input"],
            mcp_config=mcp_config if use_mcp else None,
            empty_mcp_config=empty_mcp_config,
            tool_pattern=tool_pattern if use_mcp else "",
            tool_instruction=tool_instruction if use_mcp else "",
            model=model,
            max_turns=max_turns,
        )

        score = score_task(result["result_text"], task)
        judge_score = None

        if not score["passed"] and result["result_text"].strip():
            judge_score = llm_judge(
                result["result_text"],
                task,
                empty_mcp_config=empty_mcp_config,
            )
            if judge_score["passed"]:
                score["passed"] = True
                score["overridden_by_judge"] = True

        path_check = verify_file_paths(result["result_text"], source_root)

        status = "PASS" if score["passed"] else "FAIL"
        if score.get("overridden_by_judge"):
            status = "PASS*"

        elapsed = result.get("elapsed_seconds", 0)
        num_turns = result.get("num_turns", "?")
        cost = result.get("cost_usd", 0) or 0
        in_tok = result.get("input_tokens", 0) or 0
        out_tok = result.get("output_tokens", 0) or 0

        print(
            f"  {status:<5s}  {elapsed:5.1f}s  turns={num_turns}"
            f"  tokens={in_tok + out_tok:,}  ${cost:.4f}"
        )

        results.append(
            {
                "task_id": task_id,
                "category": task.get("category", ""),
                "difficulty": task.get("difficulty", ""),
                "score": score,
                "judge_score": judge_score,
                "path_verification": path_check,
                "result_text": result["result_text"][:2000],
                "elapsed_seconds": elapsed,
                "num_turns": result.get("num_turns", 0),
                "cost_usd": cost,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            }
        )

    return {
        "condition": condition,
        "model": model,
        "max_turns": max_turns,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }


def save_results(data: dict, output_dir: Path, condition: str) -> Path:
    """Save results to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"{condition}_{timestamp}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Results saved to {path}")
    return path
