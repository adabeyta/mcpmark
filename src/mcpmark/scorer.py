"""Scoring layers for benchmark evaluation.

Layer 1: Per-task assertions (must_contain + must_contain_any)
Layer 2: LLM judge second-pass on failures
Layer 3: File path verification against source tree
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

JUDGE_PROMPT_TEMPLATE = (
    "You are evaluating whether an answer about PyTorch internals "
    "is factually correct.\n\n"
    "[Question]: {question}\n"
    "[Reference]: {reference}\n"
    "[Answer]: {answer}\n\n"
    "Compare each technical claim in the answer against the reference. "
    "The answer is correct if it conveys the same key technical facts, "
    "even with different wording or level of detail. Minor omissions are "
    "acceptable. Factual errors are not. Ignore verbosity differences.\n\n"
    "Write your reasoning, then output exactly PASS or FAIL on its own "
    "line. Repeat the verdict on the next line."
)

FALLBACK_MARKERS = {
    "trace": ["aten", "dispatch", "native_functions"],
    "search": [".cpp", "aten", "dispatch"],
    "cuda_kernels": [".cu", "kernel"],
    "trace_module": [".py", "def "],
    "list_modules": ["linear", "conv2d", "sequential"],
    "find_tests": ["test_", "test/"],
    "cross_layer": ["aten", ".py"],
    "debugging": [".cpp", "test_", "cuda"],
    "test_utils": ["instantiate_device_type", "common"],
}

PATH_PATTERN = re.compile(
    r"(?:aten/src/ATen/|torch/|test/|c10/|caffe2/)"
    r"[A-Za-z0-9_/]+\.[a-z]{1,4}"
)


def score_assertions(answer: str, task: dict) -> dict:
    """Score using per-task must_contain + must_contain_any assertions."""
    answer = answer.lower()
    must_contain = task.get("must_contain", [])
    must_contain_any = task.get("must_contain_any", [])

    mc_hits = sum(1 for t in must_contain if t.lower() in answer)
    mc_total = len(must_contain)

    mca_hits = sum(1 for t in must_contain_any if t.lower() in answer)
    mca_total = len(must_contain_any)

    passed = (mc_hits == mc_total) and (mca_hits >= 1 if mca_total > 0 else True)

    return {
        "passed": passed,
        "must_contain_hits": mc_hits,
        "must_contain_total": mc_total,
        "must_contain_any_hits": mca_hits,
        "must_contain_any_total": mca_total,
    }


def score_fallback(answer: str, task: dict) -> dict:
    """Fallback category-level keyword scoring."""
    answer = answer.lower()
    category = task.get("category", "")
    markers = FALLBACK_MARKERS.get(category, [])
    target_words = [w.lower() for w in task["target"].split() if len(w) > 3]

    target_hits = sum(1 for w in target_words if w in answer)
    target_ratio = target_hits / max(len(target_words), 1)

    marker_hits = sum(1 for m in markers if m.lower() in answer)
    marker_ratio = marker_hits / max(len(markers), 1)

    return {
        "passed": target_ratio > 0.3 and marker_ratio >= 0.5,
        "target_ratio": round(target_ratio, 3),
        "marker_ratio": round(marker_ratio, 3),
    }


def score_task(answer: str, task: dict) -> dict:
    """Primary scorer: assertions first, fallback if no assertions defined."""
    if task.get("must_contain") or task.get("must_contain_any"):
        return score_assertions(answer, task)
    return score_fallback(answer, task)


def llm_judge(
    answer: str,
    task: dict,
    empty_mcp_config: str | Path = "",
) -> dict:
    """LLM judge second-pass. Only call when primary scorer says FAIL."""
    if not answer.strip():
        return {"passed": False, "reason": "empty answer", "judge": True}

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=task["input"],
        reference=task["target"],
        answer=answer[:3000],
    )

    cmd = [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "json",
        "--max-turns",
        "1",
        "--model",
        "haiku",
    ]
    if empty_mcp_config:
        cmd.extend(
            [
                "--mcp-config",
                str(empty_mcp_config),
                "--strict-mcp-config",
            ]
        )

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.stdout.strip():
            output = json.loads(result.stdout)
            verdict = output.get("result", "").strip()
            lines = [ln.strip().upper() for ln in verdict.split("\n") if ln.strip()]
            final = lines[-1] if lines else ""
            return {
                "passed": final == "PASS",
                "reason": verdict[:300],
                "judge": True,
            }
    except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError):
        pass

    return {"passed": False, "reason": "judge error", "judge": True}


def verify_file_paths(
    answer: str,
    source_root: str = "",
) -> dict:
    """Check that file paths in the answer exist in the source tree."""
    mentioned = set(PATH_PATTERN.findall(answer))
    if not mentioned or not source_root:
        return {"verified": 0, "total": len(mentioned), "ratio": 0.0}

    verified = []
    for p in mentioned:
        full = os.path.join(source_root, p)
        verified.append({"path": p, "exists": os.path.isfile(full)})

    exist_count = sum(1 for v in verified if v["exists"])
    total = len(verified)
    return {
        "verified": exist_count,
        "total": total,
        "ratio": round(exist_count / total, 3) if total else 0.0,
        "paths": verified,
    }
