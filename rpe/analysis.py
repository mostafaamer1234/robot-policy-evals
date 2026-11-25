"""Aggregate run results into a table and a scaling plot with 95% Wilson intervals.

    python -m rpe.analysis --runs runs --out results
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (well-behaved at 0% and 100%)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def load_results(runs: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(runs.glob("*/result.json"))]


def aggregate(results: list[dict]) -> list[dict]:
    """Pool episodes across training seeds for each (policy, demos) cell."""
    pooled: dict[tuple[str, int], dict] = defaultdict(lambda: {"n_success": 0, "n_episodes": 0, "seeds": 0, "max_reward": []})
    for r in results:
        cell = pooled[(r["policy"], r["demos"])]
        cell["n_success"] += r["n_success"]
        cell["n_episodes"] += r["n_episodes"]
        cell["seeds"] += 1
        cell["max_reward"].append(r["avg_max_reward"])
    rows = []
    for (policy, demos), c in sorted(pooled.items()):
        lo, hi = wilson_interval(c["n_success"], c["n_episodes"])
        rows.append({
            "policy": policy, "demos": demos, "seeds": c["seeds"], "episodes": c["n_episodes"],
            "success": c["n_success"] / c["n_episodes"], "ci_low": lo, "ci_high": hi,
            "avg_max_coverage": sum(c["max_reward"]) / len(c["max_reward"]),
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = ["| Policy | Demonstrations | Training seeds | Eval episodes | Success rate (95% CI) | Avg. max coverage |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['policy'].upper()} | {r['demos']} | {r['seeds']} | {r['episodes']} | "
            f"{r['success']:.0%} ({r['ci_low']:.0%}–{r['ci_high']:.0%}) | {r['avg_max_coverage']:.2f} |"
        )
    return "\n".join(lines)


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in sorted({r["policy"] for r in rows}):
        pts = [r for r in rows if r["policy"] == policy]
        x = [r["demos"] for r in pts]
        y = [100 * r["success"] for r in pts]
        err = [[100 * (r["success"] - r["ci_low"]) for r in pts], [100 * (r["ci_high"] - r["success"]) for r in pts]]
        ax.errorbar(x, y, yerr=err, marker="o", capsize=4, label=policy.upper())
    ax.set_xscale("log")
    ax.set_xlabel("Demonstrations (log scale)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("PushT: success vs. demonstrations (95% Wilson CI)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    rows = aggregate(load_results(args.runs))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
    (args.out / "summary.md").write_text(to_markdown(rows) + "\n")
    plot(rows, args.out / "scaling.png")
    print(to_markdown(rows))


if __name__ == "__main__":
    main()
