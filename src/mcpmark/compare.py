"""Compare benchmark results across conditions."""

from __future__ import annotations


def print_summary(run_data: dict) -> None:
    """Print summary for a single run."""
    results = run_data["results"]
    passed = sum(1 for r in results if r["score"]["passed"])
    total = len(results)
    total_time = sum(r["elapsed_seconds"] for r in results)
    total_cost = sum(r.get("cost_usd", 0) or 0 for r in results)
    total_turns = sum(r.get("num_turns", 0) or 0 for r in results)
    total_in = sum(r.get("input_tokens", 0) or 0 for r in results)
    total_out = sum(r.get("output_tokens", 0) or 0 for r in results)

    label = run_data["condition"].upper()

    print(f"\n--- {label} ---")
    print(f"  Accuracy:       {passed}/{total} ({passed / total:.0%})")
    print(f"  Total time:     {total_time:.1f}s")
    print(f"  Total turns:    {total_turns}")
    print(f"  Input tokens:   {total_in:,}")
    print(f"  Output tokens:  {total_out:,}")
    print(f"  Total tokens:   {total_in + total_out:,}")
    if total_cost > 0:
        print(f"  Total cost:     ${total_cost:.4f}")

    categories: dict[str, dict] = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "passed": 0}
        categories[cat]["total"] += 1
        if r["score"]["passed"]:
            categories[cat]["passed"] += 1

    print("\n  By category:")
    for cat, counts in sorted(categories.items()):
        acc = counts["passed"] / max(counts["total"], 1)
        print(f"    {cat:<20s} {counts['passed']}/{counts['total']} ({acc:.0%})")


def print_comparison(with_data: dict, without_data: dict) -> None:
    """Print side-by-side comparison."""
    w = with_data["results"]
    wo = without_data["results"]

    w_passed = sum(1 for r in w if r["score"]["passed"])
    wo_passed = sum(1 for r in wo if r["score"]["passed"])
    w_time = sum(r["elapsed_seconds"] for r in w)
    wo_time = sum(r["elapsed_seconds"] for r in wo)
    w_turns = sum(r.get("num_turns", 0) or 0 for r in w)
    wo_turns = sum(r.get("num_turns", 0) or 0 for r in wo)
    w_cost = sum(r.get("cost_usd", 0) or 0 for r in w)
    wo_cost = sum(r.get("cost_usd", 0) or 0 for r in wo)

    def _tokens(results: list) -> int:
        return sum(
            (r.get("input_tokens", 0) or 0) + (r.get("output_tokens", 0) or 0)
            for r in results
        )

    w_tok = _tokens(w)
    wo_tok = _tokens(wo)

    w_acc = w_passed / max(len(w), 1)
    wo_acc = wo_passed / max(len(wo), 1)

    print(f"\n{'=' * 70}")
    print("COMPARISON: WITH vs WITHOUT")
    print(f"{'=' * 70}")
    hdr = f"{'Metric':<25s} {'With':>15s} {'Without':>15s} {'Delta':>15s}"
    print(hdr)
    print("-" * 70)

    print(f"{'Accuracy':<25s} {w_acc:>14.0%} {wo_acc:>14.0%} {w_acc - wo_acc:>+14.0%}")
    print(f"{'Total tokens':<25s} {w_tok:>15,} {wo_tok:>15,} {w_tok - wo_tok:>+15,}")
    d_time = w_time - wo_time
    print(f"{'Total time (s)':<25s} {w_time:>15.1f} {wo_time:>15.1f} {d_time:>+15.1f}")
    d_turns = w_turns - wo_turns
    print(f"{'Total turns':<25s} {w_turns:>15d} {wo_turns:>15d} {d_turns:>+15d}")
    if w_cost > 0 or wo_cost > 0:
        d_cost = w_cost - wo_cost
        print(
            f"{'Total cost ($)':<25s} {w_cost:>15.4f} {wo_cost:>15.4f} {d_cost:>+15.4f}"
        )
    if wo_tok > 0:
        print(
            f"{'Tokens/correct answer':<25s} "
            f"{w_tok // max(w_passed, 1):>15,} "
            f"{wo_tok // max(wo_passed, 1):>15,}"
        )

    wo_by_id = {r["task_id"]: r for r in wo}
    print(f"\n{'Task':<30s} {'With':>8s} {'Without':>8s}")
    print("-" * 50)
    for r in w:
        tid = r["task_id"]
        ws = "PASS" if r["score"]["passed"] else "FAIL"
        wos = "PASS" if wo_by_id.get(tid, {}).get("score", {}).get("passed") else "FAIL"
        print(f"  {tid:<28s} {ws:>8s} {wos:>8s}")

    print()
